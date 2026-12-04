import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


OP_MAP = {
    "Conv": 0,
    "ConvTranspose": 1,
    "Add": 2,
    "Mul": 3,
    "Div": 4,
    "Erf": 5,
    "Relu": 6,
    "Sigmoid": 7,
    "HardSigmoid": 8,
    "HardSwish": 9,
    "MaxPool": 10,
    "AveragePool": 11,
    "GlobalAveragePool": 12,
    "ReduceMean": 13,
    "Resize": 14,
    "Concat": 15,
    "MatMul": 16,
    "Gemm": 17,
    "Softmax": 18,
    "Squeeze": 19,
    "Transpose": 20,
    "Flatten": 21,
    "Gather": 22,
    "Cast": 23,
}


def read_varint(buf, pos):
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def iter_fields(buf):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = read_varint(buf, pos)
        fn = tag >> 3
        wt = tag & 7
        if wt == 0:
            v, pos = read_varint(buf, pos)
            yield fn, wt, v
        elif wt == 1:
            yield fn, wt, buf[pos : pos + 8]
            pos += 8
        elif wt == 2:
            ln, pos = read_varint(buf, pos)
            yield fn, wt, buf[pos : pos + ln]
            pos += ln
        elif wt == 5:
            yield fn, wt, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported wire type {wt}")


def to_signed64(v):
    return v if v < (1 << 63) else v - (1 << 64)


def parse_packed_varints(buf):
    out = []
    pos = 0
    while pos < len(buf):
        v, pos = read_varint(buf, pos)
        out.append(to_signed64(v))
    return out


def parse_tensor(buf):
    dims = []
    dtype = 0
    name = ""
    raw = b""
    flts = []
    i32s = []
    i64s = []
    for fn, wt, val in iter_fields(buf):
        if fn == 1:
            if wt == 2:
                dims.extend(parse_packed_varints(val))
            else:
                dims.append(to_signed64(val))
        elif fn == 2:
            dtype = val
        elif fn == 4:
            if wt == 2:
                flts.extend(struct.unpack(f"<{len(val)//4}f", val))
            else:
                flts.append(struct.unpack("<f", val)[0])
        elif fn == 5:
            if wt == 2:
                i32s.extend(parse_packed_varints(val))
            else:
                i32s.append(to_signed64(val))
        elif fn == 7:
            if wt == 2:
                i64s.extend(parse_packed_varints(val))
            else:
                i64s.append(to_signed64(val))
        elif fn == 8:
            name = val.decode("utf-8", "replace")
        elif fn == 9:
            raw = val

    if dtype == 1:  # float32
        if raw:
            arr = np.frombuffer(raw, dtype=np.float32).copy()
        else:
            arr = np.array(flts, dtype=np.float32)
        if dims:
            arr = arr.reshape(dims)
        return name, 1, dims, arr
    elif dtype == 7:  # int64
        if raw:
            arr = np.frombuffer(raw, dtype=np.int64).copy()
        else:
            arr = np.array(i64s, dtype=np.int64)
        if dims:
            arr = arr.reshape(dims)
        return name, 7, dims, arr
    elif dtype == 6:  # int32
        if raw:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.int64)
        else:
            arr = np.array(i32s, dtype=np.int64)
        if dims:
            arr = arr.reshape(dims)
        return name, 7, dims, arr
    else:
        return name, dtype, dims, np.array([], dtype=np.float32)


def parse_attr(buf):
    name = ""
    typ = 0
    i = 0
    f = 0.0
    s = b""
    t = b""
    ints = []
    floats = []
    for fn, wt, val in iter_fields(buf):
        if fn == 1:
            name = val.decode("utf-8", "replace")
        elif fn == 2:
            f = struct.unpack("<f", val)[0]
        elif fn == 3:
            i = to_signed64(val)
        elif fn == 4:
            s = val
        elif fn == 5:
            t = val
        elif fn == 7:
            if wt == 2:
                floats.extend(struct.unpack(f"<{len(val)//4}f", val))
            else:
                floats.append(struct.unpack("<f", val)[0])
        elif fn == 8:
            if wt == 2:
                ints.extend(parse_packed_varints(val))
            else:
                ints.append(to_signed64(val))
        elif fn == 20:
            typ = val
    return name, typ, i, f, s, t, ints, floats


def parse_value_info_name(buf):
    for fn, wt, val in iter_fields(buf):
        if fn == 1:
            return val.decode("utf-8", "replace")
    return ""


def parse_onnx_graph(onnx_path: Path):
    data = onnx_path.read_bytes()
    graph = None
    for fn, wt, val in iter_fields(data):
        if fn == 7:
            graph = val
    assert graph is not None

    inits = {}
    graph_inputs = []
    graph_outputs = []
    raw_nodes = []

    for fn, wt, val in iter_fields(graph):
        if fn == 1:  # NodeProto
            op = ""
            ins = []
            outs = []
            attrs = {}
            for nfn, nwt, nval in iter_fields(val):
                if nfn == 1:
                    ins.append(nval.decode("utf-8"))
                elif nfn == 2:
                    outs.append(nval.decode("utf-8"))
                elif nfn == 4:
                    op = nval.decode("utf-8")
                elif nfn == 5:
                    an, at, ai, af, as_, at_, aints, aflts = parse_attr(nval)
                    attrs[an] = (at, ai, af, as_, at_, aints, aflts)
            raw_nodes.append((op, ins, outs, attrs))
        elif fn == 5:  # initializer
            tname, dtype, dims, arr = parse_tensor(val)
            inits[tname] = (dtype, dims, arr)
        elif fn == 11:  # input
            graph_inputs.append(parse_value_info_name(val))
        elif fn == 12:  # output
            graph_outputs.append(parse_value_info_name(val))

    # Filter graph_inputs to exclude initializers
    real_inputs = [x for x in graph_inputs if x not in inits]

    # Convert Constant nodes into static tensors & remove them from executable node list
    exec_nodes = []
    for op, ins, outs, attrs in raw_nodes:
        if op == "Constant":
            _, dtype, dims, arr = parse_tensor(attrs["value"][4])
            inits[outs[0]] = (dtype, dims, arr)
        else:
            if op not in OP_MAP:
                raise ValueError(f"Unsupported ONNX op: {op}")
            exec_nodes.append((op, ins, outs, attrs))

    # Assign contiguous tensor IDs
    tensor_ids = {}
    tensors = []  # list of (name, dtype, dims, np_array_or_None)

    def ensure_tensor(name):
        if name == "":
            return 0xFFFFFFFF
        if name in tensor_ids:
            return tensor_ids[name]
        tid = len(tensors)
        tensor_ids[name] = tid
        if name in inits:
            dt, dims, arr = inits[name]
            tensors.append((name, dt, dims, arr))
        else:
            tensors.append((name, 1, [], None))
        return tid

    in_ids = [ensure_tensor(x) for x in real_inputs]
    for name in list(inits.keys()):
        ensure_tensor(name)
    for op, ins, outs, attrs in exec_nodes:
        for x in ins:
            ensure_tensor(x)
        for x in outs:
            ensure_tensor(x)
    out_ids = [ensure_tensor(x) for x in graph_outputs]

    return {
        "inputs": in_ids,
        "outputs": out_ids,
        "tensors": tensors,
        "nodes": exec_nodes,
        "tensor_ids": tensor_ids,
    }


def pack_node_attrs(op, attrs):
    # 64-byte POD matching C++ QOcrNodeAttrs:
    # int32 strides[2], dilations[2], pads[4], kernel_shape[2], group, auto_pad,
    #       axis, keepdims, transA, transB, count_include_pad, perm[4]  -> 21 ints? wait: let's align cleanly!
    # Let's use 16 int32s (64 bytes) + 2 float32s (8 bytes) = 72 bytes total:
    # strides[2], dilations[2], pads[4], kernel_shape[2], group, auto_pad, axis, keepdims, transA, transB (16 ints)
    # count_include_pad, perm[4], pad_reserved[3] (8 ints) -> 24 ints = 96 bytes + 2 floats = 104 bytes.
    strides = [1, 1]
    dilations = [1, 1]
    pads = [0, 0, 0, 0]
    kshape = [0, 0]
    group = 1
    auto_pad = 0
    axis = 0
    keepdims = 1
    transA = 0
    transB = 0
    count_include_pad = 1
    perm = [0, 1, 2, 3]
    alpha = 1.0
    beta = 1.0
    if op == "HardSigmoid":
        alpha = 0.2
        beta = 0.5

    if "strides" in attrs:
        v = attrs["strides"][5]
        strides = [v[0], v[1] if len(v) > 1 else v[0]]
    if "dilations" in attrs:
        v = attrs["dilations"][5]
        dilations = [v[0], v[1] if len(v) > 1 else v[0]]
    if "pads" in attrs:
        v = attrs["pads"][5]
        if len(v) == 2:
            pads = [v[0], v[1], v[0], v[1]]
        elif len(v) >= 4:
            pads = [v[0], v[1], v[2], v[3]]
    if "kernel_shape" in attrs:
        v = attrs["kernel_shape"][5]
        kshape = [v[0], v[1] if len(v) > 1 else v[0]]
    if "group" in attrs:
        group = int(attrs["group"][1])
    if "auto_pad" in attrs:
        ap = attrs["auto_pad"][3].decode("utf-8", "replace")
        auto_pad = 1 if ap == "SAME_UPPER" else 0
    if "axis" in attrs:
        axis = int(attrs["axis"][1])
    if "axes" in attrs:
        v = attrs["axes"][5]
        if v:
            axis = int(v[0])
    if "keepdims" in attrs:
        keepdims = int(attrs["keepdims"][1])
    if "transA" in attrs:
        transA = int(attrs["transA"][1])
    if "transB" in attrs:
        transB = int(attrs["transB"][1])
    if "count_include_pad" in attrs:
        count_include_pad = int(attrs["count_include_pad"][1])
    if "perm" in attrs:
        v = attrs["perm"][5]
        perm = [v[i] if i < len(v) else i for i in range(4)]
    if "alpha" in attrs:
        alpha = float(attrs["alpha"][2])
    if "beta" in attrs:
        beta = float(attrs["beta"][2])

    ints = (
        strides
        + dilations
        + pads
        + kshape
        + [group, auto_pad, axis, keepdims, transA, transB, count_include_pad]
        + perm
        + [0, 0, 0]
    )
    assert len(ints) == 24
    return struct.pack("<24i2f", *(ints + [alpha, beta]))


def write_qocr(raw_dir: Path, out_path: Path):
    # Merge config.json + det.yml + rec_dict.txt
    cfg_path = raw_dir / "config.json"
    cfg_bytes = cfg_path.read_bytes() if cfg_path.exists() else b"{}"
    dict_lines = [c for c in (raw_dir / "rec_dict.txt").read_text(encoding="utf-8").split("\n") if c]
    dict_bytes = "\n".join(dict_lines).encode("utf-8")

    graph_names = ["det", "rec", "rec2", "judge9"]
    buf = bytearray()
    buf += b"QOCR1\x00\x00\x00"
    buf += struct.pack("<IIII", 1, len(graph_names), len(cfg_bytes), len(dict_bytes))
    buf += cfg_bytes
    buf += dict_bytes

    for gname in graph_names:
        g = parse_onnx_graph(raw_dir / f"{gname}.onnx")
        name_b = gname.encode("utf-8")[:31].ljust(32, b"\x00")
        buf += name_b
        buf += struct.pack("<III", len(g["inputs"]), len(g["outputs"]), len(g["tensors"]))
        for tid in g["inputs"]:
            buf += struct.pack("<I", tid)
        for tid in g["outputs"]:
            buf += struct.pack("<I", tid)

        # Tensors
        for tname, dt, dims, arr in g["tensors"]:
            raw_bytes = b""
            if arr is not None:
                raw_bytes = np.ascontiguousarray(arr).tobytes()
            ndim = len(dims)
            assert ndim <= 8
            padded_dims = list(dims) + [0] * (8 - ndim)
            buf += struct.pack("<II8qQ", dt, ndim, *padded_dims, len(raw_bytes))
            if raw_bytes:
                buf += raw_bytes

        # Nodes
        buf += struct.pack("<I", len(g["nodes"]))
        for op, ins, outs, attrs in g["nodes"]:
            op_id = OP_MAP[op]
            in_ids = [g["tensor_ids"][x] if x != "" else 0xFFFFFFFF for x in ins]
            out_ids = [g["tensor_ids"][x] for x in outs]
            assert len(in_ids) <= 8 and len(out_ids) <= 4
            in_pad = in_ids + [0xFFFFFFFF] * (8 - len(in_ids))
            out_pad = out_ids + [0xFFFFFFFF] * (4 - len(out_ids))
            buf += struct.pack("<III8I4I", op_id, len(in_ids), len(out_ids), *in_pad, *out_pad)
            buf += pack_node_attrs(op, attrs)

        print(f"Packed graph '{gname}': tensors={len(g['tensors'])}, nodes={len(g['nodes'])}, inputs={len(g['inputs'])}, outputs={len(g['outputs'])}")

    out_path.write_bytes(bytes(buf))
    print(f"Wrote {out_path} ({len(buf) / (1024*1024):.2f} MB)")


def write_verify_ref(raw_dir: Path, test_img_path: Path, out_bin: Path, out_json: Path):
    sys.path.insert(0, str(raw_dir))
    from runtime.line_engine import LineOCR

    ocr = LineOCR(raw_dir, threads=4, runtime={"backend": "onnxruntime", "precision": "fp32", "ort_low_memory": False})
    res = ocr.read(str(test_img_path))
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"End-to-end LineOCR on {test_img_path.name}: {len(res['lines'])} lines, det={res['timing']['det_ms']}ms, rec={res['timing']['rec_ms']}ms")

    # Export deterministic per-graph tensor golden references
    img = cv2.imread(str(test_img_path), cv2.IMREAD_COLOR)
    # 1) det input (1, 3, 256, 256) resized test patch
    det_rgb = cv2.resize(img, (256, 256)).astype(np.float32) / 255.0
    det_mean = np.array([0.485, 0.456, 0.406], np.float32)
    det_std = np.array([0.229, 0.224, 0.225], np.float32)
    det_in = np.ascontiguousarray(((det_rgb - det_mean) / det_std).transpose(2, 0, 1)[None])
    det_sess = ort.InferenceSession(str(raw_dir / "det.onnx"), providers=["CPUExecutionProvider"])
    det_out = np.ascontiguousarray(det_sess.run(None, {det_sess.get_inputs()[0].name: det_in})[0]).astype(np.float32)

    # 2) rec & rec2 input (1, 3, 48, 320) from a real crop of the page
    line0 = res["lines"][0]
    b = np.array(line0["box"], dtype=np.float32)
    x0, y0 = max(0, int(b[:, 0].min())), max(0, int(b[:, 1].min()))
    x1, y1 = min(img.shape[1], int(b[:, 0].max())), min(img.shape[0], int(b[:, 1].max()))
    crop = img[y0:y1, x0:x1]
    crop_r = cv2.resize(crop, (320, 48)).astype(np.float32) / 255.0
    rec_in = np.ascontiguousarray(((crop_r - 0.5) / 0.5).transpose(2, 0, 1)[None])
    rec_sess = ort.InferenceSession(str(raw_dir / "rec.onnx"), providers=["CPUExecutionProvider"])
    rec_out = np.ascontiguousarray(rec_sess.run(None, {rec_sess.get_inputs()[0].name: rec_in})[0]).astype(np.float32)
    rec2_sess = ort.InferenceSession(str(raw_dir / "rec2.onnx"), providers=["CPUExecutionProvider"])
    rec2_out = np.ascontiguousarray(rec2_sess.run(None, {rec2_sess.get_inputs()[0].name: rec_in})[0]).astype(np.float32)

    # 3) judge9 input (1, 1, 48, 80)
    gray = cv2.cvtColor(cv2.resize(crop, (80, 48)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 127.5 - 1.0
    j9_in = np.ascontiguousarray(gray[None, None])
    j9_sess = ort.InferenceSession(str(raw_dir / "judge9.onnx"), providers=["CPUExecutionProvider"])
    j9_out = np.ascontiguousarray(j9_sess.run(None, {j9_sess.get_inputs()[0].name: j9_in})[0]).astype(np.float32)

    # Pack verify_text_ref.bin: QREF1 magic + 4 records (name[32], in_ndim, in_dims[4], out_ndim, out_dims[4], in_f32, out_f32)
    records = [
        ("det", det_in, det_out),
        ("rec", rec_in, rec_out),
        ("rec2", rec2_in := rec_in, rec2_out),
        ("judge9", j9_in, j9_out),
    ]
    rbuf = bytearray()
    rbuf += b"QREF1\x00\x00\x00"
    rbuf += struct.pack("<I", len(records))
    for name, inp, outp in records:
        rbuf += name.encode("utf-8")[:31].ljust(32, b"\x00")
        in_d = list(inp.shape) + [1] * (4 - inp.ndim)
        out_d = list(outp.shape) + [1] * (4 - outp.ndim)
        rbuf += struct.pack("<I4II4I", inp.ndim, *in_d, outp.ndim, *out_d)
        rbuf += inp.tobytes()
        rbuf += outp.tobytes()
        print(f"Ref '{name}': in={list(inp.shape)} out={list(outp.shape)} out_sum={float(outp.sum()):.4f}")
    out_bin.write_bytes(bytes(rbuf))
    print(f"Wrote {out_bin} ({len(rbuf) / 1024:.1f} KB)")


if __name__ == "__main__":
    root = Path(r"C:\Users\pmand\Documents\Codex\qtensor-ocr")
    raw_dir = root / "models" / "openthai22_text_raw"
    write_qocr(raw_dir, root / "models" / "openthai22_text.qocr")
    write_verify_ref(
        raw_dir,
        root / "test_data" / "recruit_p1.png",
        root / "models" / "verify_text_ref.bin",
        root / "models" / "verify_text_expected.json",
    )
