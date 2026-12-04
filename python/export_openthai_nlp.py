import gzip
import json
import shutil
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "models" / "openthai20_nlp_raw"
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "android-app" / "assets" / "models"
WHL_URL = (
    "https://huggingface.co/iapp/OpenThai2.0-NLP-Core-Lite/resolve/main/"
    "openthai2_0_nlp_core_lite-0.2.2-py3-none-any.whl"
)
WHL_NAME = "openthai2_0_nlp_core_lite-0.2.2-py3-none-any.whl"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_openthai_text as pb  # pure-Python ONNX protobuf reader


def ensure_assets() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    whl_path = RAW_DIR / WHL_NAME
    if not whl_path.exists():
        print(f"Downloading {WHL_URL} ...")
        urllib.request.urlretrieve(WHL_URL, whl_path)
    pkg_dir = RAW_DIR / "openthai_nlp_core_lite"
    if not (pkg_dir / "assets" / "manifest.json").exists():
        with zipfile.ZipFile(whl_path) as z:
            for m in z.namelist():
                if m.endswith((".py", ".onnx", ".json", ".npz", ".gz")) and "dist-info" not in m:
                    z.extract(m, RAW_DIR)
    return pkg_dir


def parse_onnx_initializers(onnx_path: Path) -> dict:
    raw = onnx_path.read_bytes()
    gb = None
    for f, wt, val in pb.iter_fields(raw):
        if f == 7:
            gb = val
            break
    if gb is None:
        raise RuntimeError(f"No GraphProto in {onnx_path}")

    out = {}
    for f, wt, val in pb.iter_fields(gb):
        if f != 5:
            continue
        name, dt, dims, arr = pb.parse_tensor(val)
        if dt in (2, 3):
            raw_b = b""
            i32 = []
            for fn2, wt2, val2 in pb.iter_fields(val):
                if fn2 == 5:
                    if wt2 == 2:
                        i32.extend(pb.parse_packed_varints(val2))
                    else:
                        i32.append(pb.to_signed64(val2))
                elif fn2 == 9:
                    raw_b = val2
            np_dt = np.uint8 if dt == 2 else np.int8
            if raw_b:
                arr = np.frombuffer(raw_b, dtype=np_dt).copy()
            elif i32:
                arr = np.array(i32, dtype=np_dt)
            else:
                arr = np.zeros(dims if dims else [1], dtype=np_dt)
            if dims:
                arr = arr.reshape(dims)
        out[name] = (dt, list(dims), arr)
    return out


def pack_qnlp(pkg_dir: Path, out_qnlp: Path):
    assets = pkg_dir / "assets"
    manifest = json.loads((assets / "manifest.json").read_text(encoding="utf-8"))
    ws_manifest = json.loads((assets / "wordseg" / "manifest.json").read_text(encoding="utf-8"))

    # Build patched charclass table uint16[1114112]
    N_CLASSES = 13
    classes = np.load(assets / "wordseg" / "charclass.npz")["classes"].astype(np.uint16)
    vocab = ws_manifest["vocab"]
    for idx, ch in enumerate(vocab):
        classes[ord(ch)] = N_CLASSES + idx
    assert classes.shape == (1114112,)

    # Build Lexicon sorted uint64 hashes for word lengths 2..max_len
    with gzip.open(assets / "wordseg" / "lexicon.txt.gz", "rt", encoding="utf-8") as f:
        words = f.read().split("\n")
    max_len = int(ws_manifest.get("max_word_len", 16))
    HASH_MUL = np.uint64(0x9E3779B97F4A7C15)
    groups = {}
    for w in words:
        if 2 <= len(w) <= max_len and not any(c.isspace() for c in w):
            groups.setdefault(len(w), []).append(w)

    lex_tables = []
    for n in sorted(groups):
        ws = groups[n]
        codes = np.frombuffer("".join(ws).encode("utf-32-le", "surrogatepass"), np.uint32).reshape(len(ws), n)
        c64 = codes.astype(np.uint64)
        h = c64[:, 0].copy()
        for j in range(1, n):
            h = h * HASH_MUL + c64[:, j]
        uniq = np.unique(h)
        lex_tables.append((n, uniq))

    chars_inits = parse_onnx_initializers(assets / "chars.int8.onnx")
    tower_inits = parse_onnx_initializers(assets / "tower.int8.onnx")
    ner_inits = parse_onnx_initializers(assets / "head.ner.int8.onnx")
    upos_inits = parse_onnx_initializers(assets / "head.upos.int8.onnx")

    # Canonical tensor entries: (name, dtype_code [0=f32,1=i8,2=u8], np.ndarray, float_scale, int32_zp)
    tensors = []

    def add_f32(cname, inits, oname):
        arr = np.ascontiguousarray(inits[oname][2], dtype=np.float32)
        tensors.append((cname, 0, arr, 1.0, 0))

    def add_q(cname, inits, qname, sname, zpname, is_u8=False):
        dt = 2 if is_u8 else 1
        np_dt = np.uint8 if is_u8 else np.int8
        arr = np.ascontiguousarray(inits[qname][2], dtype=np_dt)
        sc = float(np.ravel(inits[sname][2])[0]) if np.size(inits[sname][2]) == 1 else None
        zp = int(np.ravel(inits[zpname][2])[0]) if zpname in inits and np.size(inits[zpname][2]) > 0 else 0
        if sc is None:
            raise RuntimeError(f"Expected scalar scale for {sname}")
        tensors.append((cname, dt, arr, sc, zp))

    def add_lstm_dir(prefix, inits, w_name, r_name, b_name, ws_name, wz_name, rs_name, rz_name, dir_idx=0):
        # W_quantized: [D, in, 4*H], R_quantized: [D, H, 4*H], B: [D, 8*H]
        Wq = np.ascontiguousarray(inits[w_name][2][dir_idx], dtype=np.int8)
        Rq = np.ascontiguousarray(inits[r_name][2][dir_idx], dtype=np.int8)
        Bf = np.ascontiguousarray(inits[b_name][2][dir_idx], dtype=np.float32)
        Ws = float(np.ravel(inits[ws_name][2])[dir_idx])
        Wzp = int(np.ravel(inits[wz_name][2])[dir_idx]) if np.size(inits[wz_name][2]) > dir_idx else 0
        Rs = float(np.ravel(inits[rs_name][2])[dir_idx])
        Rzp = int(np.ravel(inits[rz_name][2])[dir_idx]) if np.size(inits[rz_name][2]) > dir_idx else 0
        tensors.append((f"{prefix}.W", 1, Wq, Ws, Wzp))
        tensors.append((f"{prefix}.R", 1, Rq, Rs, Rzp))
        tensors.append((f"{prefix}.B", 0, Bf, 1.0, 0))

    # --- chars ---
    add_f32("chars.emb", chars_inits, "emb")
    add_f32("chars.lex_table", chars_inits, "lex_table")
    add_f32("chars.space_emb", chars_inits, "space_emb")
    for k in range(3):
        add_f32(f"chars.conv{k}_w", chars_inits, f"conv{k}_w")
        add_f32(f"chars.conv{k}_b", chars_inits, f"conv{k}_b")
    for lyr in range(2):
        for d_idx, d_tag in enumerate(["f", "b"]):
            add_lstm_dir(
                f"chars.lstm{lyr}.{d_tag}", chars_inits,
                f"lstm{lyr}_W_quantized", f"lstm{lyr}_R_quantized", f"lstm{lyr}_B",
                f"lstm{lyr}_W_scale", f"lstm{lyr}_W_zero_point",
                f"lstm{lyr}_R_scale", f"lstm{lyr}_R_zero_point",
                dir_idx=d_idx,
            )
    add_q("chars.out_w", chars_inits, "out_w_quantized", "out_w_scale", "out_w_zero_point", is_u8=False)
    add_f32("chars.out_b", chars_inits, "out_b")

    # --- tower ---
    add_q("tower.wemb", tower_inits, "m.wemb.weight_quantized", "m.wemb.weight_scale", "m.wemb.weight_zero_point", is_u8=True)
    add_q("tower.wspace", tower_inits, "m.wspace.weight_quantized", "m.wspace.weight_scale", "m.wspace.weight_zero_point", is_u8=True)
    tower_lstms = [
        ("tower.lstm0.f", "onnx::LSTM_529", "onnx::LSTM_530", "onnx::LSTM_531"),
        ("tower.lstm0.b", "onnx::LSTM_551", "onnx::LSTM_552", "onnx::LSTM_553"),
        ("tower.lstm1.f", "onnx::LSTM_573", "onnx::LSTM_574", "onnx::LSTM_575"),
        ("tower.lstm1.b", "onnx::LSTM_595", "onnx::LSTM_596", "onnx::LSTM_597"),
    ]
    for pfx, wn, rn, bn in tower_lstms:
        add_lstm_dir(
            pfx, tower_inits,
            f"{wn}_quantized", f"{rn}_quantized", bn,
            f"{wn}_scale", f"{wn}_zero_point",
            f"{rn}_scale", f"{rn}_zero_point",
            dir_idx=0,
        )

    # --- head.ner ---
    add_q("ner.own", ner_inits, "own.weight_quantized", "own.weight_scale", "own.weight_zero_point", is_u8=True)
    add_q("ner.inp_w", ner_inits, "onnx::MatMul_246_quantized", "onnx::MatMul_246_scale", "onnx::MatMul_246_zero_point", is_u8=False)
    add_f32("ner.inp_b", ner_inits, "inp.bias")
    ner_lstms = [
        ("ner.lstm.f", "onnx::LSTM_266", "onnx::LSTM_267", "onnx::LSTM_268"),
        ("ner.lstm.b", "onnx::LSTM_288", "onnx::LSTM_289", "onnx::LSTM_290"),
    ]
    for pfx, wn, rn, bn in ner_lstms:
        add_lstm_dir(
            pfx, ner_inits,
            f"{wn}_quantized", f"{rn}_quantized", bn,
            f"{wn}_scale", f"{wn}_zero_point",
            f"{rn}_scale", f"{rn}_zero_point",
            dir_idx=0,
        )
    add_q("ner.out_w", ner_inits, "onnx::MatMul_291_quantized", "onnx::MatMul_291_scale", "onnx::MatMul_291_zero_point", is_u8=False)
    add_f32("ner.out_b", ner_inits, "out.bias")

    # --- head.upos ---
    add_q("upos.w", upos_inits, "onnx::MatMul_6_quantized", "onnx::MatMul_6_scale", "onnx::MatMul_6_zero_point", is_u8=False)
    add_f32("upos.b", upos_inits, "lin.bias")

    ner_labels = list(manifest["heads"]["ner"]["labels"])
    upos_labels = list(manifest["heads"]["upos"]["labels"])
    word_buckets = int(manifest["word_buckets"])

    out_qnlp.parent.mkdir(parents=True, exist_ok=True)
    with open(out_qnlp, "wb") as f:
        f.write(b"QNLP")
        f.write(struct.pack("<III", 1, len(lex_tables), len(tensors)))
        f.write(struct.pack("<II", word_buckets, len(classes)))
        f.write(classes.tobytes())

        for lab_list in (ner_labels, upos_labels):
            f.write(struct.pack("<I", len(lab_list)))
            for s in lab_list:
                sb = s.encode("utf-8")
                f.write(struct.pack("<H", len(sb)))
                f.write(sb)

        for n_len, arr in lex_tables:
            f.write(struct.pack("<II", n_len, len(arr)))
            f.write(np.ascontiguousarray(arr, dtype=np.uint64).tobytes())

        for name, dt, arr, sc, zp in tensors:
            nb = name.encode("utf-8")
            raw_b = arr.tobytes()
            f.write(struct.pack("<HBB", len(nb), dt, arr.ndim))
            f.write(nb)
            for d in arr.shape:
                f.write(struct.pack("<I", d))
            f.write(struct.pack("<fiQ", float(sc), int(zp), len(raw_b)))
            f.write(raw_b)

    sz_mb = out_qnlp.stat().st_size / (1024 * 1024)
    print(f"Packed {out_qnlp} ({sz_mb:.2f} MB), {len(tensors)} tensors, lexicon lengths={len(lex_tables)}")


def build_verify_ref(pkg_dir: Path, out_ref: Path):
    sys.path.insert(0, str(RAW_DIR))
    from openthai_nlp_core_lite._runtime import HeadsRuntime, NLPCore, _bio_ids, _decimal, _latin, word_bucket
    from openthai_nlp_core_lite import _wordseg as ws_mod

    assets = pkg_dir / "assets"
    core = NLPCore(model_dir=assets, threads=2)
    rt = core.rt

    texts = [
        "กรมอุตุนิยมวิทยาประกาศเตือนฝนตกหนักในจังหวัดเชียงใหม่",
        "บริษัท มณี (แคปปิตอล) จำกัด นายปราโมทย์ สามี 17 หมู่ที่ 7 ตำบลคำเตย อำเภอเมืองนครพนม จังหวัดนครพนม 48000 โทร 66956856734 วันที่ 30/10/2026 จำนวนเงิน 188.40 บาท",
        "123/45 ถนนรัชดาภิเษก แขวงดินแดง เขตดินแดง กรุงเทพมหานคร 10400",
    ]

    with open(out_ref, "wb") as f:
        f.write(b"NLPR")
        f.write(struct.pack("<II", 1, len(texts)))

        for t in texts:
            # Single-line exact char + tower + ner + upos intermediate tensors
            idx = np.array([j for j, c in enumerate(t) if not c.isspace()], dtype=np.int64)
            flat = "".join(t[j] for j in idx)
            sp_char = np.zeros(len(flat), dtype=np.int64)
            sp_char[1:] = idx[1:] != idx[:-1] + 1

            codes = ws_mod._codes(flat)[None, :]
            lens = np.array([len(flat)], dtype=np.int64)
            ids = rt.seg._ids[codes].astype(np.int64)
            bits = rt.seg.lexicon.bits(codes, lens).astype(np.int64)
            lower, states = rt.own_sess.run(["lower", "states"], {
                "ids": ids, "space": sp_char[None, :], "lengths": lens, "bits": bits
            })

            logits = np.maximum(lower[0, :, 0], lower[0, :, 1])
            allowed = ~np.isin(codes[0], ws_mod.NO_START)
            allowed[1:] &= ~np.isin(codes[0, :-1], ws_mod.LEADING)
            model_st = (logits >= 0.0) & allowed
            lat = _latin(codes[0])
            dec = _decimal(codes[0])
            same = np.zeros(len(flat), bool)
            same[1:] = (dec[1:] & dec[:-1]) | (lat[1:] & lat[:-1])
            gap = sp_char.astype(bool)
            cut = gap | (model_st & ~same)
            cut[0] = True
            st = np.flatnonzero(cut)
            en = np.append(st[1:], len(flat))
            W = len(st)
            s_in = states[0][st][None, :, :].astype(np.float32)
            e_in = states[0][en - 1][None, :, :].astype(np.float32)
            wsp_in = gap[st].astype(np.int64)[None, :]
            wh_in = np.array([word_bucket(flat[a:b], 131072) for a, b in zip(st, en)], dtype=np.int64)[None, :]
            wlen_in = np.array([W], dtype=np.int64)

            u, we = rt.tower.run(["u", "we"], {"s": s_in, "e": e_in, "wsp": wsp_in, "wh": wh_in, "wlen": wlen_in})
            ner_logits = rt.head("ner").run(None, {"u": u, "we": we, "s": s_in, "e": e_in, "wlen": wlen_in, "wh": wh_in})[0]
            upos_logits = rt.head("upos").run(None, {"u": u})[0]

            ner_ids = _bio_ids(ner_logits[0], rt.labels("ner"))
            spans = [(int(idx[a]), int(idx[b - 1] + 1)) for a, b in zip(st, en)]
            ents = rt.entities("ner", {"spans": spans, "ner": ner_ids})
            words = [t[a:b] for a, b in spans]

            tb = t.encode("utf-8")
            f.write(struct.pack("<I", len(tb)))
            f.write(tb)
            f.write(struct.pack("<II", len(flat), W))

            for arr in (lower[0], states[0], u[0], ner_logits[0], upos_logits[0]):
                a32 = np.ascontiguousarray(arr, dtype=np.float32)
                f.write(struct.pack("<I", a32.size))
                f.write(a32.tobytes())

            f.write(struct.pack("<I", len(words)))
            for w in words:
                wb = w.encode("utf-8")
                f.write(struct.pack("<H", len(wb)))
                f.write(wb)

            f.write(struct.pack("<I", len(ents)))
            for a, b, etype in ents:
                eb = t[a:b].encode("utf-8")
                lb = etype.encode("utf-8")
                f.write(struct.pack("<HH", len(lb), len(eb)))
                f.write(lb)
                f.write(eb)

            print(f"Ref text ({len(flat)} chars, {W} words): {[(etype, t[a:b]) for a, b, etype in ents]}")

    print(f"Wrote parity reference: {out_ref}")


def main():
    pkg_dir = ensure_assets()
    out_qnlp = MODELS_DIR / "openthai20_nlp_lite.qnlp"
    pack_qnlp(pkg_dir, out_qnlp)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_qnlp, ASSETS_DIR / out_qnlp.name)
    print(f"Copied to {ASSETS_DIR / out_qnlp.name}")
    build_verify_ref(pkg_dir, MODELS_DIR / "verify_nlp_ref.bin")


if __name__ == "__main__":
    main()
