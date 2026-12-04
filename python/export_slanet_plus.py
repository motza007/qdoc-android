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
import export_pp_doclayout as epd


OP_MAP = dict(epd.OP_MAP)


def slice_encoder_and_fold_bn(onnx_path: Path):
    data = onnx_path.read_bytes()
    graph = next(val for fn, wt, val in eot.iter_fields(data) if fn == 7 and wt == 2)

    inits = {}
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

    # Fixed 488x488 shape constants eliminating dynamic Shape->Slice->Concat chains
    fixed_i64_inits = {
        canon("helper.concat.1"): np.array([1, 96, 31, 31], dtype=np.int64),
        canon("helper.concat.3"): np.array([1, 96, 61, 61], dtype=np.int64),
        canon("helper.concat.5"): np.array([1, 96, 122, 122], dtype=np.int64),
        canon("helper.concat.6"): np.array([1, 96, 256], dtype=np.int64),
    }
    for k, arr in fixed_i64_inits.items():
        inits[k] = (7, list(arr.shape), arr)

    target_fea = canon("p2o.pd_op.transpose.0.0")
    prod_map = {}
    for idx, (op, ins, outs, attrs) in enumerate(clean_nodes):
        for o in outs:
            prod_map[o] = idx

    needed = set()
    stack = [target_fea]
    visited = set()
    while stack:
        t = stack.pop()
        if not t or t in visited:
            continue
        visited.add(t)
        if t in fixed_i64_inits:
            continue
        if t in prod_map:
            nidx = prod_map[t]
            needed.add(nidx)
            for inp in clean_nodes[nidx][1]:
                stack.append(inp)

    sliced_nodes = [clean_nodes[i] for i in sorted(needed)]

    conv_by_out = {}
    folded_nodes = []
    bn_count = 0
    for op, ins, outs, attrs in sliced_nodes:
        if op == "BatchNormalization":
            conv_idx = conv_by_out.get(ins[0])
            if conv_idx is None:
                raise RuntimeError(f"BN {outs[0]} does not follow Conv")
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
                raise ValueError(f"Unsupported encoder ONNX op: {op}")
            out_idx = len(folded_nodes)
            folded_nodes.append((op, ins, outs, attrs))
            if op == "Conv":
                conv_by_out[outs[0]] = out_idx

    print(f"SLANet_plus encoder: folded {bn_count} BN nodes -> {len(folded_nodes)} active ops")

    enc_tensor_ids = {}
    enc_tensors = []

    def ensure_enc_tensor(name: str):
        if name == "":
            return 0xFFFFFFFF
        if name in enc_tensor_ids:
            return enc_tensor_ids[name]
        tid = len(enc_tensors)
        enc_tensor_ids[name] = tid
        if name in inits:
            dt, dims, arr = inits[name]
            enc_tensors.append((name, dt, dims, arr))
        else:
            enc_tensors.append((name, 1, [], None))
        return tid

    enc_in_ids = [ensure_enc_tensor("x")]
    for op, ins, outs, attrs in folded_nodes:
        for x in ins:
            ensure_enc_tensor(x)
        for x in outs:
            ensure_enc_tensor(x)
    enc_out_ids = [ensure_enc_tensor(target_fea)]

    enc_graph = {
        "name": "encoder",
        "inputs": enc_in_ids,
        "outputs": enc_out_ids,
        "tensors": enc_tensors,
        "nodes": folded_nodes,
        "tensor_ids": enc_tensor_ids,
    }

    # Extract SLAHead decoder weights in canonical order
    dec_specs = [
        ("linear_0.w_0", False),
        ("linear_1.w_0", False),
        ("linear_1.b_0", False),
        ("linear_2.w_0", False),
        ("gru_cell_0.w_0", True),   # pre-transpose [768, 146] -> [146, 768]
        ("gru_cell_0.b_0", False),
        ("gru_cell_0.w_1", True),   # pre-transpose [768, 256] -> [256, 768]
        ("gru_cell_0.b_1", False),
        ("linear_3.w_0", False),
        ("linear_3.b_0", False),
        ("linear_4.w_0", False),
        ("linear_4.b_0", False),
        ("linear_5.w_0", False),
        ("linear_5.b_0", False),
        ("linear_6.w_0", False),
        ("linear_6.b_0", False),
    ]
    dec_tensors = []
    dec_out_ids = []
    for tid, (wname, do_t) in enumerate(dec_specs):
        _, dims, arr = inits[canon(wname)]
        f32 = arr.astype(np.float32, copy=True)
        if do_t:
            f32 = np.ascontiguousarray(f32.T)
        dims = list(f32.shape)
        dec_tensors.append((wname, 1, dims, np.ascontiguousarray(f32)))
        dec_out_ids.append(tid)

    dec_graph = {
        "name": "decoder_weights",
        "inputs": [],
        "outputs": dec_out_ids,
        "tensors": dec_tensors,
        "nodes": [],
        "tensor_ids": {},
    }

    return enc_graph, dec_graph, data


def write_qtable(graphs: list[dict], out_path: Path):
    cfg_bytes = b'{"model":"SLANet_plus","license":"Apache-2.0","input_size":[488,488],"num_classes":50,"max_steps":500}'
    dict_bytes = b""

    buf = bytearray()
    buf += b"QOCR1\x00\x00\x00"
    buf += struct.pack("<IIII", 1, len(graphs), len(cfg_bytes), len(dict_bytes))
    buf += cfg_bytes
    buf += dict_bytes

    fp16_cnt = 0
    for g in graphs:
        name_b = g["name"].encode("utf-8")[:31].ljust(32, b"\x00")
        buf += name_b
        buf += struct.pack("<III", len(g["inputs"]), len(g["outputs"]), len(g["tensors"]))
        for tid in g["inputs"]:
            buf += struct.pack("<I", tid)
        for tid in g["outputs"]:
            buf += struct.pack("<I", tid)

        for _, dt, dims, arr in g["tensors"]:
            raw_bytes = np.ascontiguousarray(arr).tobytes() if arr is not None else b""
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
    print(f"Wrote {out_path} ({len(raw) / (1024*1024):.2f} MB), graphs={len(graphs)}, fp16_tensors={fp16_cnt}")
    print(f"SHA-256: {sha}")
    return sha


def write_verify_ref(raw_onnx: bytes, test_img_path: Path, out_bin: Path):
    def make_vi_noshape(name: str):
        tt = epd.pb_field(1, 0, epd.encode_varint(1))
        tp = epd.pb_field(1, 2, tt)
        return epd.pb_field(1, 2, name.encode("utf-8")) + epd.pb_field(2, 2, tp)

    parts = []
    for fn, wt, val in eot.iter_fields(raw_onnx):
        if fn == 7 and wt == 2:
            gp = []
            for gfn, gwt, gval in eot.iter_fields(val):
                if gfn == 12:
                    continue
                gp.append(epd.pb_field(gfn, gwt, epd.encode_varint(gval) if gwt == 0 else gval))
            for nm in ["p2o.pd_op.transpose.0.0", "fetch_name_0", "fetch_name_1"]:
                gp.append(epd.pb_field(12, 2, make_vi_noshape(nm)))
            parts.append(epd.pb_field(7, 2, b"".join(gp)))
        else:
            parts.append(epd.pb_field(fn, wt, epd.encode_varint(val) if wt == 0 else val))

    sess = ort.InferenceSession(b"".join(parts), providers=["CPUExecutionProvider"])

    im = Image.open(test_img_path).convert("RGB")
    w, h = im.size
    scale = 488.0 / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    im_r = im.resize((nw, nh), Image.BILINEAR)
    arr = np.asarray(im_r, dtype=np.float32)[:, :, ::-1] / 255.0  # BGR order matches inference.yml
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    pad = np.zeros((488, 488, 3), dtype=np.float32)
    pad[:nh, :nw, :] = arr
    inp = np.ascontiguousarray(pad.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    fea, loc_preds, struct_probs = sess.run(None, {"x": inp})
    # Trim trailing unused slot after <eos>=49 if ONNX Loop appended an extra zero step
    ids = struct_probs[0].argmax(-1).tolist()
    valid_len = len(ids)
    for idx, tid in enumerate(ids):
        if tid == 49:
            valid_len = idx + 1
            break
    fea = np.ascontiguousarray(fea, dtype=np.float32)
    loc_preds = np.ascontiguousarray(loc_preds[:, :valid_len, :], dtype=np.float32)
    struct_probs = np.ascontiguousarray(struct_probs[:, :valid_len, :], dtype=np.float32)

    records = [
        ("table_encoder", inp, fea),
        ("table_struct", inp, struct_probs),
        ("table_loc", inp, loc_preds),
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
    onnx_p = Path(hf_hub_download("xberg-io/paddleocr-onnx-models", "v2/table/SLANet_plus.onnx"))
    enc_g, dec_g, raw_onnx = slice_encoder_and_fold_bn(onnx_p)
    write_qtable([enc_g, dec_g], root / "models" / "slanet_plus.qtable")

    # Crop a real financial table image to test verify_table_ref.bin
    src_doc = Path(r"C:\Users\pmand\.gemini\antigravity\brain\b7059aa7-2916-46f5-823f-2f3fd55ba50a\scratch\unseen_bench\13_doclay_1.jpg")
    tmp_crop = Path(r"C:\Users\pmand\.gemini\antigravity\brain\b7059aa7-2916-46f5-823f-2f3fd55ba50a\scratch\verify_table_crop.png")
    if src_doc.exists():
        im = Image.open(src_doc).convert("RGB")
        w, h = im.size
        im.crop((0, int(h * 0.35), w, int(h * 0.95))).save(tmp_crop)
        test_img = tmp_crop
    else:
        test_img = root / "test_data" / "recruit_p1.png"
    write_verify_ref(raw_onnx, test_img, root / "models" / "verify_table_ref.bin")
