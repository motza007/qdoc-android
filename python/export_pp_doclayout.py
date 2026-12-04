import hashlib
import struct
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_openthai_text as eot


OP_MAP = dict(eot.OP_MAP)
OP_MAP.update({
    "Sqrt": 24,
    "Reshape": 25,
    "Split": 26,
})


def encode_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def pb_field(fn: int, wt: int, payload: bytes) -> bytes:
    tag = encode_varint((fn << 3) | wt)
    if wt == 2:
        return tag + encode_varint(len(payload)) + payload
    return tag + payload


def make_value_info_f32(name: str, dims: list[int]) -> bytes:
    dims_pb = b"".join(
        pb_field(1, 2, pb_field(1, 0, encode_varint(d)))
        for d in dims
    )
    shape_pb = pb_field(1, 2, dims_pb)
    tt_pb = pb_field(1, 0, encode_varint(1)) + pb_field(2, 2, shape_pb)  # elem_type=FLOAT
    tp_pb = pb_field(1, 2, tt_pb)
    return pb_field(1, 2, name.encode("utf-8")) + pb_field(2, 2, tp_pb)


def build_raw_onnx_with_outputs(onnx_bytes: bytes, extra_outputs: list[tuple[str, list[int]]]) -> bytes:
    # Rebuild ModelProto keeping every field except replacing GraphProto.output with extra_outputs
    model_parts = []
    for fn, wt, val in eot.iter_fields(onnx_bytes):
        if fn == 7 and wt == 2:
            g_parts = []
            for gfn, gwt, gval in eot.iter_fields(val):
                if gfn == 12:
                    continue
                if gwt == 0:
                    g_parts.append(pb_field(gfn, gwt, encode_varint(gval)))
                else:
                    g_parts.append(pb_field(gfn, gwt, gval))
            for oname, odims in extra_outputs:
                g_parts.append(pb_field(12, 2, make_value_info_f32(oname, odims)))
            model_parts.append(pb_field(7, 2, b"".join(g_parts)))
        else:
            if wt == 0:
                model_parts.append(pb_field(fn, wt, encode_varint(val)))
            else:
                model_parts.append(pb_field(fn, wt, val))
    return b"".join(model_parts)


def parse_layout_graph(onnx_path: Path):
    data = onnx_path.read_bytes()
    graph = next(val for fn, wt, val in eot.iter_fields(data) if fn == 7 and wt == 2)

    inits = {}
    graph_inputs = []
    raw_nodes = []

    for fn, wt, val in eot.iter_fields(graph):
        if fn == 1:
            op = ""
            ins, outs, attrs = [], [], {}
            for nfn, nwt, nval in eot.iter_fields(val):
                if nfn == 1:
                    ins.append(nval.decode("utf-8"))
                elif nfn == 2:
                    outs.append(nval.decode("utf-8"))
                elif nfn == 4:
                    op = nval.decode("utf-8")
                elif nfn == 5:
                    an, at, ai, af, as_, at_, aints, aflts = eot.parse_attr(nval)
                    attrs[an] = (at, ai, af, as_, at_, aints, aflts)
            raw_nodes.append((op, ins, outs, attrs))
        elif fn == 5:
            tname, dtype, dims, arr = eot.parse_tensor(val)
            inits[tname] = (dtype, dims, arr)
        elif fn == 11:
            graph_inputs.append(eot.parse_value_info_name(val))

    # Extract Constant nodes into inits and resolve Identity aliases
    alias = {}

    def canon(name: str) -> str:
        while name in alias:
            name = alias[name]
        return name

    clean_nodes = []
    for op, ins, outs, attrs in raw_nodes:
        if op == "Constant":
            _, dtype, dims, arr = eot.parse_tensor(attrs["value"][4])
            inits[outs[0]] = (dtype, dims, arr)
        elif op == "Identity":
            alias[outs[0]] = canon(ins[0])
        else:
            clean_nodes.append((op, [canon(x) for x in ins], outs, attrs))

    target_boxes = canon("p2o.pd_op.multiply.10.0")
    target_scores = canon("p2o.pd_op.concat.4.0")

    # Backward slice from target_boxes & target_scores (drops NMS, TopK, scale_factor tail)
    prod_map = {}
    for idx, (op, ins, outs, attrs) in enumerate(clean_nodes):
        for o in outs:
            prod_map[o] = idx

    needed = set()
    stack = [target_boxes, target_scores]
    visited_tensors = set()
    while stack:
        t = stack.pop()
        if not t or t in visited_tensors:
            continue
        visited_tensors.add(t)
        if t in prod_map:
            nidx = prod_map[t]
            needed.add(nidx)
            for inp in clean_nodes[nidx][1]:
                stack.append(inp)

    sliced_nodes = [clean_nodes[i] for i in sorted(needed)]

    # Fold Conv + BatchNormalization
    conv_by_out = {}
    folded_nodes = []
    bn_count = 0
    for op, ins, outs, attrs in sliced_nodes:
        if op == "BatchNormalization":
            conv_idx = conv_by_out.get(ins[0])
            if conv_idx is None:
                raise RuntimeError(f"BN {outs[0]} does not immediately follow Conv")
            c_op, c_ins, c_outs, c_attrs = folded_nodes[conv_idx]
            w_name = c_ins[1]
            _, w_dims, w_arr = inits[w_name]
            w = w_arr.astype(np.float32, copy=True)

            if len(c_ins) >= 3 and c_ins[2]:
                b_old = inits[c_ins[2]][2].astype(np.float32, copy=True)
            else:
                b_old = np.zeros(w_dims[0], dtype=np.float32)

            gamma = inits[ins[1]][2].astype(np.float32)
            beta = inits[ins[2]][2].astype(np.float32)
            mean = inits[ins[3]][2].astype(np.float32)
            var = inits[ins[4]][2].astype(np.float32)
            eps = float(attrs["epsilon"][2]) if "epsilon" in attrs else 1e-5

            scale = gamma / np.sqrt(var + eps)
            w_new = w * scale.reshape(-1, 1, 1, 1)
            b_new = (b_old - mean) * scale + beta

            new_w_name = w_name + "__folded_bn"
            new_b_name = outs[0] + "__folded_bias"
            inits[new_w_name] = (1, list(w_new.shape), np.ascontiguousarray(w_new, dtype=np.float32))
            inits[new_b_name] = (1, list(b_new.shape), np.ascontiguousarray(b_new, dtype=np.float32))
            folded_nodes[conv_idx] = (c_op, [c_ins[0], new_w_name, new_b_name], outs, c_attrs)
            bn_count += 1
        else:
            if op not in OP_MAP:
                raise ValueError(f"Unsupported ONNX op after slicing: {op}")
            out_idx = len(folded_nodes)
            folded_nodes.append((op, ins, outs, attrs))
            if op == "Conv":
                conv_by_out[outs[0]] = out_idx

    print(f"Folded {bn_count} BatchNormalization nodes -> {len(folded_nodes)} active ops")

    # Assign contiguous tensor IDs (store large FP32 weights as FP16 dtype=10)
    tensor_ids = {}
    tensors = []

    def ensure_tensor(name: str):
        if name == "":
            return 0xFFFFFFFF
        if name in tensor_ids:
            return tensor_ids[name]
        tid = len(tensors)
        tensor_ids[name] = tid
        if name in inits:
            dt, dims, arr = inits[name]
            if dt == 1 and arr is not None and arr.size >= 64:
                arr16 = np.ascontiguousarray(arr.astype(np.float16))
                tensors.append((name, 10, dims, arr16))
            else:
                tensors.append((name, dt, dims, arr))
        else:
            tensors.append((name, 1, [], None))
        return tid

    in_ids = [ensure_tensor("image")]
    for op, ins, outs, attrs in folded_nodes:
        for x in ins:
            ensure_tensor(x)
        for x in outs:
            ensure_tensor(x)
    out_ids = [ensure_tensor(target_boxes), ensure_tensor(target_scores)]

    return {
        "inputs": in_ids,
        "outputs": out_ids,
        "tensors": tensors,
        "nodes": folded_nodes,
        "tensor_ids": tensor_ids,
        "target_boxes": target_boxes,
        "target_scores": target_scores,
        "raw_onnx": data,
    }


def write_qlayout(g: dict, out_path: Path):
    cfg_bytes = b'{"model":"PP-DocLayout-M","license":"Apache-2.0","input_size":[640,640],"num_classes":23}'
    dict_bytes = b""

    buf = bytearray()
    buf += b"QOCR1\x00\x00\x00"
    buf += struct.pack("<IIII", 1, 1, len(cfg_bytes), len(dict_bytes))
    buf += cfg_bytes
    buf += dict_bytes

    name_b = b"layout".ljust(32, b"\x00")
    buf += name_b
    buf += struct.pack("<III", len(g["inputs"]), len(g["outputs"]), len(g["tensors"]))
    for tid in g["inputs"]:
        buf += struct.pack("<I", tid)
    for tid in g["outputs"]:
        buf += struct.pack("<I", tid)

    fp16_cnt = 0
    for _, dt, dims, arr in g["tensors"]:
        raw_bytes = b""
        if arr is not None:
            raw_bytes = np.ascontiguousarray(arr).tobytes()
        if dt == 10:
            fp16_cnt += 1
        ndim = len(dims)
        assert ndim <= 8
        padded_dims = list(dims) + [0] * (8 - ndim)
        buf += struct.pack("<II8qQ", dt, ndim, *padded_dims, len(raw_bytes))
        if raw_bytes:
            buf += raw_bytes

    buf += struct.pack("<I", len(g["nodes"]))
    for op, ins, outs, attrs in g["nodes"]:
        op_id = OP_MAP[op]
        in_ids = [g["tensor_ids"][x] if x != "" else 0xFFFFFFFF for x in ins]
        out_ids = [g["tensor_ids"][x] for x in outs]
        assert len(in_ids) <= 8 and len(out_ids) <= 4
        in_pad = in_ids + [0xFFFFFFFF] * (8 - len(in_ids))
        out_pad = out_ids + [0xFFFFFFFF] * (4 - len(out_ids))
        buf += struct.pack("<III8I4I", op_id, len(in_ids), len(out_ids), *in_pad, *out_pad)
        buf += eot.pack_node_attrs(op, attrs)

    raw = bytes(buf)
    out_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"Wrote {out_path} ({len(raw) / (1024*1024):.2f} MB), fp16_tensors={fp16_cnt}")
    print(f"SHA-256: {sha}")
    return sha


def write_verify_ref(g: dict, test_img_path: Path, out_bin: Path):
    patched_onnx = build_raw_onnx_with_outputs(
        g["raw_onnx"],
        [
            (g["target_boxes"], [1, 8500, 4]),
            (g["target_scores"], [1, 23, 8500]),
        ],
    )
    sess = ort.InferenceSession(patched_onnx, providers=["CPUExecutionProvider"])

    im = Image.open(test_img_path).convert("RGB").resize((640, 640), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    inp = np.ascontiguousarray(((arr - mean) / std)[None, ...], dtype=np.float32)
    sf = np.array([[1.0, 1.0]], dtype=np.float32)

    boxes, scores = sess.run(None, {"image": inp, "scale_factor": sf})
    boxes = np.ascontiguousarray(boxes, dtype=np.float32)
    scores = np.ascontiguousarray(scores, dtype=np.float32)

    records = [
        ("layout_boxes", inp, boxes),
        ("layout_scores", inp, scores),
    ]
    rbuf = bytearray()
    rbuf += b"QREF1\x00\x00\x00"
    rbuf += struct.pack("<I", len(records))
    for name, i_arr, o_arr in records:
        rbuf += name.encode("utf-8")[:31].ljust(32, b"\x00")
        in_d = list(i_arr.shape) + [1] * (4 - i_arr.ndim)
        out_d = list(o_arr.shape) + [1] * (4 - o_arr.ndim)
        rbuf += struct.pack("<I4II4I", i_arr.ndim, *in_d, o_arr.ndim, *out_d)
        rbuf += i_arr.tobytes()
        rbuf += o_arr.tobytes()
        print(f"Ref '{name}': in={list(i_arr.shape)} out={list(o_arr.shape)} sum={float(o_arr.sum()):.4f}")

    out_bin.write_bytes(bytes(rbuf))
    print(f"Wrote {out_bin} ({len(rbuf) / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    root = Path(r"C:\Users\pmand\Documents\Codex\qtensor-ocr")
    onnx_p = Path(hf_hub_download("rizzoaiacademy/rizzo-ocr", "PP-DocLayout-M/inference.onnx"))
    g = parse_layout_graph(onnx_p)
    write_qlayout(g, root / "models" / "pp_doclayout_m.qlayout")
    test_img = root / "test_data" / "recruit_p1.png"
    if not test_img.exists():
        test_img = next((root / "test_data").glob("*.png"))
    write_verify_ref(g, test_img, root / "models" / "verify_layout_ref.bin")
