import struct
from pathlib import Path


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


def parse_attr(buf):
    name = ""
    typ = 0
    ints = []
    floats = []
    i = 0
    f = 0.0
    s = b""
    for fn, wt, val in iter_fields(buf):
        if fn == 1:
            name = val.decode("utf-8", "replace")
        elif fn == 2:
            f = struct.unpack("<f", val)[0]
        elif fn == 3:
            i = val if val < (1 << 63) else val - (1 << 64)
        elif fn == 4:
            s = val
        elif fn == 7:
            floats.append(struct.unpack("<f", val)[0])
        elif fn == 8:
            ints.append(val if val < (1 << 63) else val - (1 << 64))
        elif fn == 20:
            typ = val
    return name, typ, i, f, s, ints, floats


def inspect_onnx(path: Path):
    data = path.read_bytes()
    graph = None
    for fn, wt, val in iter_fields(data):
        if fn == 7:
            graph = val
    ops = {}
    dtypes = set()
    node_count = 0
    init_count = 0
    const_nodes = 0
    for fn, wt, val in iter_fields(graph):
        if fn == 1:  # NodeProto
            node_count += 1
            op = ""
            attrs = {}
            for nfn, nwt, nval in iter_fields(val):
                if nfn == 4:
                    op = nval.decode("utf-8")
                elif nfn == 5:
                    an, at, ai, af, as_, aints, aflts = parse_attr(nval)
                    attrs[an] = (at, ai, af, as_[:32], aints, aflts)
            if op == "Constant":
                const_nodes += 1
            if op not in ops:
                ops[op] = {"count": 0, "attrs": set(), "samples": []}
            ops[op]["count"] += 1
            for k in attrs:
                ops[op]["attrs"].add(k)
            if len(ops[op]["samples"]) < 2 and op != "Constant":
                ops[op]["samples"].append(attrs)
        elif fn == 5:  # TensorProto initializer
            init_count += 1
            for tfn, twt, tval in iter_fields(val):
                if tfn == 2:
                    dtypes.add(tval)
    print(f"=== {path.name} (nodes={node_count}, consts={const_nodes}, inits={init_count}, dtypes={sorted(dtypes)}) ===")
    for op, info in sorted(ops.items()):
        print(f"  {op:20s} x{info['count']:<4d} attrs={sorted(info['attrs'])}")
        for smp in info["samples"]:
            if smp:
                summary = {k: (v[1] if v[0] == 2 else v[2] if v[0] == 1 else v[3].decode("utf-8", "replace") if v[0] == 3 else v[4] if v[0] == 7 else v[5] if v[0] == 6 else f"type={v[0]}") for k, v in smp.items()}
                print(f"      sample: {summary}")


base = Path(r"C:\Users\pmand\Documents\Codex\qtensor-ocr\models\openthai22_text_raw")
for m in ["det.onnx", "rec.onnx", "rec2.onnx", "judge9.onnx"]:
    inspect_onnx(base / m)
