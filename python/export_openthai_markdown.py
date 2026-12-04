import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from hf_prefix_geometry_shim import normalized_2d_position_pages

QK = 32


class PureSafetensorsFile:
    def __init__(self, path: Path):
        self.f = open(path, "rb")
        hlen = struct.unpack("<Q", self.f.read(8))[0]
        self.header = json.loads(self.f.read(hlen).decode("utf-8"))
        self.data_start = 8 + hlen

    def info(self, name: str):
        meta = self.header[name]
        return meta["dtype"], tuple(meta["shape"]), meta["data_offsets"]

    def read_f32(self, name: str) -> np.ndarray:
        dtype, shape, (off0, off1) = self.info(name)
        self.f.seek(self.data_start + off0)
        raw = self.f.read(off1 - off0)
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        elif dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        elif dtype == "BF16":
            u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return u32.view(np.float32).reshape(shape)
        elif dtype == "I64":
            return np.frombuffer(raw, dtype="<i8").reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dtype} for {name}")

    def close(self):
        self.f.close()


def gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def pad_cols_32(W: np.ndarray) -> np.ndarray:
    M, N = W.shape
    rem = N % QK
    if rem == 0:
        return W
    pad = QK - rem
    return np.pad(W, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)


def pack_q4_0_4x_fp16(W: np.ndarray, chunk_rows: int = 4096) -> bytes:
    W = pad_cols_32(np.asarray(W, dtype=np.float32))
    M, N = W.shape
    assert M % 4 == 0 and N % QK == 0, f"Bad shape {(M, N)}"
    B = N // QK
    chunks = []
    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        sub = W[r0:r1]
        G = (r1 - r0) // 4
        blocks = sub.reshape(G, 4, B, QK).transpose(0, 2, 1, 3)
        amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
        scale_f32 = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float32)
        inv_scale = np.where(amax > 0.0, 7.0 / amax, 0.0).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale), -8, 7).astype(np.int8) + np.int8(8)
        low = q[..., :16].astype(np.uint8)
        high = q[..., 16:].astype(np.uint8)
        nibs = (low | (high << 4)).reshape(G, B, 64)
        scale_f16 = np.ascontiguousarray(scale_f32.reshape(G, B, 4), dtype="<f2")
        scale_bytes = scale_f16.view(np.uint8).reshape(G, B, 8)
        chunks.append(np.ascontiguousarray(np.concatenate([scale_bytes, nibs], axis=-1)).tobytes())
    return b"".join(chunks)


def pack_q8_0_4x_fp16(W: np.ndarray, chunk_rows: int = 4096) -> bytes:
    W = pad_cols_32(np.asarray(W, dtype=np.float32))
    M, N = W.shape
    assert M % 4 == 0 and N % QK == 0, f"Bad shape {(M, N)}"
    B = N // QK
    chunks = []
    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        sub = W[r0:r1]
        G = (r1 - r0) // 4
        blocks = sub.reshape(G, 4, B, QK).transpose(0, 2, 1, 3)
        amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
        scale_f32 = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
        inv_scale = np.where(amax > 0.0, 127.0 / amax, 0.0).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale), -127, 127).astype(np.int8).reshape(G, B, 128)
        scale_f16 = np.ascontiguousarray(scale_f32.reshape(G, B, 4), dtype="<f2")
        scale_bytes = scale_f16.view(np.uint8).reshape(G, B, 8)
        chunks.append(np.ascontiguousarray(np.concatenate([scale_bytes, q.view(np.uint8)], axis=-1)).tobytes())
    return b"".join(chunks)


def write_blob(f, data: bytes) -> None:
    f.write(struct.pack("<Q", len(data)))
    pos = f.tell()
    pad = (64 - (pos % 64)) % 64
    if pad:
        f.write(b"\x00" * pad)
    step = 16 * 1024 * 1024
    mv = memoryview(data)
    for off in range(0, len(data), step):
        f.write(mv[off : off + step])


def export_qtok(raw_dir: Path, out_path: Path, vocab_size: int = 72512) -> List[int]:
    tj = json.loads((raw_dir / "tokenizer.json").read_text(encoding="utf-8"))
    b2u = gpt2_bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    model_vocab: Dict[str, int] = tj["model"]["vocab"]
    added_tokens: List[dict] = tj.get("added_tokens", [])

    id_to_bytes: List[bytes] = [b""] * vocab_size
    is_special: List[int] = [0] * vocab_size
    for tok_str, tid in model_vocab.items():
        if 0 <= tid < vocab_size:
            id_to_bytes[tid] = bytes(u2b[ch] for ch in tok_str if ch in u2b)

    added_map: Dict[str, int] = {}
    for item in added_tokens:
        tid = int(item["id"])
        content = item["content"]
        added_map[content] = tid
        if 0 <= tid < vocab_size:
            id_to_bytes[tid] = content.encode("utf-8")
            is_special[tid] = 1 if item.get("special", False) else 0

    prompt_toks = ["</s>", "<s>", "<predict_bbox>", "<predict_classes>", "<output_markdown>", "<predict_text_in_pic>"]
    prompt_ids = [added_map[t] for t in prompt_toks]

    with open(out_path, "wb") as f:
        f.write(b"QMDT")
        f.write(struct.pack("<IIII", 1, vocab_size, 0, len(prompt_ids)))  # bos=0, eos=2, pad=1
        f.write(struct.pack("<III", 0, 2, 1))
        for pid in prompt_ids:
            f.write(struct.pack("<i", pid))
        for tid in range(vocab_size):
            b = id_to_bytes[tid]
            f.write(struct.pack("<HB", len(b), is_special[tid]))
            f.write(b)

    print(f"Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB) | vocab={vocab_size} | prompt={prompt_ids}")
    return prompt_ids


def export_qmd1(raw_dir: Path, out_path: Path):
    cfg = json.loads((raw_dir / "config.json").read_text(encoding="utf-8"))
    sf = PureSafetensorsFile(raw_dir / "model.safetensors")

    vit_layers = 27
    vit_dim = 1152
    vit_heads = 16
    vit_mlp = 4304
    dec_layers = int(cfg["decoder"]["decoder_layers"])  # 10
    dec_dim = int(cfg["decoder"]["d_model"])  # 1024
    dec_ffn = int(cfg["decoder"]["decoder_ffn_dim"])  # 4096
    dec_q_heads = int(cfg["decoder"]["decoder_attention_heads"])  # 16
    dec_kv_heads = int(cfg["self_attention_kv_heads"])  # 8
    vocab_size = int(cfg["vocab_size"])  # 72512

    def rf32(k: str) -> np.ndarray:
        return sf.read_f32(k).astype("<f4")

    with open(out_path, "wb") as f:
        f.write(b"QMD1\x00\x00\x00\x00")
        # Header: version=1, quant_vit=0(Q4), quant_dec=0(Q4), vit_layers, vit_dim, vit_heads, vit_mlp,
        #         dec_layers, dec_dim, dec_ffn, dec_q_heads, dec_kv_heads, vocab_size, eos_id, pad_id
        f.write(
            struct.pack(
                "<15I",
                1,  # version
                1,  # quant_vit: 1 = Q8_0_4x for precision across 27 ViT layers
                0,  # quant_dec: 0 = Q4_0_4x for decoder linears & embed
                vit_layers,
                vit_dim,
                vit_heads,
                vit_mlp,
                dec_layers,
                dec_dim,
                dec_ffn,
                dec_q_heads,
                dec_kv_heads,
                vocab_size,
                2,  # eos_id
                1,  # pad_id
            )
        )

        # 1. Vision patch_generator + pos_embed (FP16) + cls_token (FP32)
        write_blob(f, rf32("encoder.model_encoder.radio_model.model.patch_generator.cls_token.token").tobytes())
        pos_f16 = sf.read_f32("encoder.model_encoder.radio_model.model.patch_generator.pos_embed").astype("<f2")
        write_blob(f, pos_f16.tobytes())
        write_blob(f, pack_q8_0_4x_fp16(rf32("encoder.model_encoder.radio_model.model.patch_generator.embedder.weight")))

        # 2. 27 ViT blocks (Q8_0_4x for lossless Vision features)
        for i in range(vit_layers):
            p = f"encoder.model_encoder.radio_model.model.blocks.{i}"
            write_blob(f, rf32(f"{p}.norm1.weight").tobytes())
            write_blob(f, rf32(f"{p}.norm1.bias").tobytes())
            write_blob(f, pack_q8_0_4x_fp16(rf32(f"{p}.attn.qkv.weight")))
            write_blob(f, rf32(f"{p}.attn.qkv.bias").tobytes())
            write_blob(f, pack_q8_0_4x_fp16(rf32(f"{p}.attn.proj.weight")))
            write_blob(f, rf32(f"{p}.attn.proj.bias").tobytes())
            write_blob(f, rf32(f"{p}.norm2.weight").tobytes())
            write_blob(f, rf32(f"{p}.norm2.bias").tobytes())
            write_blob(f, pack_q8_0_4x_fp16(rf32(f"{p}.mlp.fc1.weight")))
            write_blob(f, rf32(f"{p}.mlp.fc1.bias").tobytes())
            write_blob(f, pack_q8_0_4x_fp16(rf32(f"{p}.mlp.fc2.weight")))
            write_blob(f, rf32(f"{p}.mlp.fc2.bias").tobytes())

        # 3. Neck (Q8_0_4x for precision)
        write_blob(f, pack_q8_0_4x_fp16(rf32("encoder.conv1.weight").squeeze(-1)))
        write_blob(f, rf32("encoder.conv1.bias").tobytes())
        write_blob(f, rf32("encoder.layer_norm1.weight").tobytes())
        write_blob(f, rf32("encoder.layer_norm1.bias").tobytes())
        # conv2 weight is [1024, 1024, 1, 4] -> transpose to [1024, 4, 1024] -> reshape [1024, 4096]
        #Wait: in RadioWithNeck, features before conv2 are [1, 1024, H/16, W/16]; conv2 kernel [1024, 1024, 1, 4]
        # operates on 4 horizontal patches: patch(c, x+k) -> flatten as [4 patches x 1024 channels] = transpose(0,2,3,1) or keep [c, k]!
        # Let's store as [1024, 4*1024] matching input ordered [k=0..3][c=0..1023]: permute(0, 2, 3, 1) -> [1024, 1, 4, 1024]!
        c2w = rf32("encoder.conv2.weight").transpose(0, 2, 3, 1).reshape(1024, 4096)
        write_blob(f, pack_q8_0_4x_fp16(c2w))
        write_blob(f, rf32("encoder.layer_norm2.weight").tobytes())
        write_blob(f, rf32("encoder.layer_norm2.bias").tobytes())
        write_blob(f, pack_q8_0_4x_fp16(rf32("encoder.sum_proj.weight")))
        write_blob(f, rf32("encoder.sum_proj.bias").tobytes())
        write_blob(f, rf32("encoder.layer_norm3.weight").tobytes())
        write_blob(f, rf32("encoder.layer_norm3.bias").tobytes())

        # 4. Decoder tied embeddings/lm_head (Q4_0_4x) + norms
        write_blob(f, pack_q4_0_4x_fp16(rf32("decoder.embed_tokens.weight")))
        write_blob(f, rf32("decoder.layernorm_embedding.weight").tobytes())
        write_blob(f, rf32("decoder.layernorm_embedding.bias").tobytes())
        write_blob(f, rf32("decoder.layer_norm.weight").tobytes())
        write_blob(f, rf32("decoder.layer_norm.bias").tobytes())

        # 5. 10 Decoder layers (Q4_0_4x)
        for i in range(dec_layers):
            p = f"decoder.layers.{i}"
            write_blob(f, rf32(f"{p}.self_attn_layer_norm.weight").tobytes())
            write_blob(f, rf32(f"{p}.self_attn_layer_norm.bias").tobytes())
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"]:
                write_blob(f, pack_q4_0_4x_fp16(rf32(f"{p}.self_attn.{proj}.weight")))
                write_blob(f, rf32(f"{p}.self_attn.{proj}.bias").tobytes())
            write_blob(f, rf32(f"{p}.final_layer_norm.weight").tobytes())
            write_blob(f, rf32(f"{p}.final_layer_norm.bias").tobytes())
            write_blob(f, pack_q4_0_4x_fp16(rf32(f"{p}.fc1.weight")))
            write_blob(f, rf32(f"{p}.fc1.bias").tobytes())
            write_blob(f, pack_q4_0_4x_fp16(rf32(f"{p}.fc2.weight")))
            write_blob(f, rf32(f"{p}.fc2.bias").tobytes())

    sf.close()
    print(f"Exported {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB)")


@torch.no_grad()
def write_verify_ref_md(raw_dir: Path, test_img: Path, prompt_ids: List[int], out_bin: Path):
    sf = PureSafetensorsFile(raw_dir / "model.safetensors")

    def gt(name: str) -> torch.Tensor:
        return torch.from_numpy(sf.read_f32(name))

    # Resize test image to small NaViT size (max 256x256) for fast exact PyTorch reference
    img = Image.open(test_img).convert("RGB")
    w0, h0 = img.size
    scale = min(256.0 / max(w0, h0), 1.0)
    cw, ch = max(1, int(w0 * scale)), max(1, int(h0 * scale))
    img_r = np.asarray(img.resize((cw, ch), Image.Resampling.BILINEAR))
    # NaViT grid pad (H%16==0, W%64==0) top-left white
    ph = ((ch + 15) // 16) * 16
    pw = ((cw + 63) // 64) * 64
    canvas = np.full((ph, pw, 3), 255, dtype=np.uint8)
    canvas[:ch, :cw] = img_r

    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    t_img = torch.from_numpy((canvas.astype(np.float32) / 255.0 - mean) / std).permute(2, 0, 1).contiguous()
    patches = t_img.unfold(1, 16, 16).unfold(2, 16, 16).permute(1, 2, 0, 3, 4).reshape(-1, 768)

    # Vision forward
    x = F.linear(patches, gt("encoder.model_encoder.radio_model.model.patch_generator.embedder.weight")).unsqueeze(0)
    pos_embed = gt("encoder.model_encoder.radio_model.model.patch_generator.pos_embed")
    x = normalized_2d_position_pages(
        torch, patches=x, pos_embed=pos_embed, source_rows=128, source_cols=128,
        image_sizes=[(ph, pw)], patch_size=16, content_sizes=[(ch, cw)], content_normalized=True
    )
    cls_tok = gt("encoder.model_encoder.radio_model.model.patch_generator.cls_token.token").unsqueeze(0)
    hidden = torch.cat((cls_tok, x), dim=1)

    for i in range(27):
        p = f"encoder.model_encoder.radio_model.model.blocks.{i}"
        h = F.layer_norm(hidden, (1152,), gt(f"{p}.norm1.weight"), gt(f"{p}.norm1.bias"), eps=1e-6)
        qkv = F.linear(h, gt(f"{p}.attn.qkv.weight"), gt(f"{p}.attn.qkv.bias"))
        B, S, _ = qkv.shape
        qkv = qkv.view(B, S, 3, 16, 72).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        attn = attn.transpose(1, 2).reshape(B, S, 1152)
        hidden = hidden + F.linear(attn, gt(f"{p}.attn.proj.weight"), gt(f"{p}.attn.proj.bias"))

        h2 = F.layer_norm(hidden, (1152,), gt(f"{p}.norm2.weight"), gt(f"{p}.norm2.bias"), eps=1e-6)
        m = F.gelu(F.linear(h2, gt(f"{p}.mlp.fc1.weight"), gt(f"{p}.mlp.fc1.bias")))
        hidden = hidden + F.linear(m, gt(f"{p}.mlp.fc2.weight"), gt(f"{p}.mlp.fc2.bias"))

    summary = hidden[:, [0, 1]].flatten(1)
    feats = hidden[:, 10:]
    feats = F.conv1d(feats.transpose(1, 2), gt("encoder.conv1.weight"), gt("encoder.conv1.bias")).transpose(1, 2)
    feats = F.layer_norm(feats, (1024,), gt("encoder.layer_norm1.weight"), gt("encoder.layer_norm1.bias"), eps=1e-6)
    feats = feats.transpose(1, 2).reshape(1, 1024, ph // 16, pw // 16)
    feats = F.conv2d(feats, gt("encoder.conv2.weight"), stride=(1, 4)).flatten(2).transpose(1, 2)
    feats = F.layer_norm(feats, (1024,), gt("encoder.layer_norm2.weight"), gt("encoder.layer_norm2.bias"), eps=1e-6)
    summary = F.layer_norm(F.linear(summary, gt("encoder.sum_proj.weight"), gt("encoder.sum_proj.bias")),
                           (1024,), gt("encoder.layer_norm3.weight"), gt("encoder.layer_norm3.bias"), eps=1e-6).unsqueeze(1)
    vision_prefix = torch.cat((feats, summary), dim=1)[0]  # [V, 1024]

    # Decoder forward over [vision_prefix, prompt_ids]
    emb_w = gt("decoder.embed_tokens.weight")
    pids = torch.tensor(prompt_ids, dtype=torch.long)
    text_emb = F.embedding(pids, emb_w) * math.sqrt(1024.0)
    dh = torch.cat((vision_prefix, text_emb), dim=0).unsqueeze(0)
    dh = F.layer_norm(dh, (1024,), gt("decoder.layernorm_embedding.weight"), gt("decoder.layernorm_embedding.bias"), eps=1e-5)

    seq = dh.shape[1]
    causal = torch.tril(torch.ones(seq, seq, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
    for i in range(10):
        p = f"decoder.layers.{i}"
        h = F.layer_norm(dh, (1024,), gt(f"{p}.self_attn_layer_norm.weight"), gt(f"{p}.self_attn_layer_norm.bias"), eps=1e-5)
        q = F.linear(h, gt(f"{p}.self_attn.q_proj.weight"), gt(f"{p}.self_attn.q_proj.bias")).view(1, seq, 16, 64).transpose(1, 2)
        k = F.linear(h, gt(f"{p}.self_attn.k_proj.weight"), gt(f"{p}.self_attn.k_proj.bias")).view(1, seq, 8, 64).transpose(1, 2)
        v = F.linear(h, gt(f"{p}.self_attn.v_proj.weight"), gt(f"{p}.self_attn.v_proj.bias")).view(1, seq, 8, 64).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), attn_mask=causal)
        dh = dh + F.linear(a.transpose(1, 2).reshape(1, seq, 1024), gt(f"{p}.self_attn.out_proj.weight"), gt(f"{p}.self_attn.out_proj.bias"))

        h2 = F.layer_norm(dh, (1024,), gt(f"{p}.final_layer_norm.weight"), gt(f"{p}.final_layer_norm.bias"), eps=1e-5)
        m = F.gelu(F.linear(h2, gt(f"{p}.fc1.weight"), gt(f"{p}.fc1.bias")))
        dh = dh + F.linear(m, gt(f"{p}.fc2.weight"), gt(f"{p}.fc2.bias"))

    dh = F.layer_norm(dh, (1024,), gt("decoder.layer_norm.weight"), gt("decoder.layer_norm.bias"), eps=1e-5)
    logits = F.linear(dh[0, -1], emb_w).numpy().astype("<f4")
    top1 = int(np.argmax(logits))
    sf.close()

    with open(out_bin, "wb") as f:
        f.write(b"QMR1\x00\x00\x00\x00")
        f.write(struct.pack("<6I", ph, pw, ch, cw, patches.shape[0], vision_prefix.shape[0]))
        f.write(struct.pack("<I", len(prompt_ids)))
        for pid in prompt_ids:
            f.write(struct.pack("<i", pid))
        f.write(patches.numpy().astype("<f4").tobytes())
        f.write(vision_prefix.numpy().astype("<f4").tobytes())
        f.write(logits.tobytes())

    print(f"Wrote {out_bin}: padded=({ph},{pw}) content=({ch},{cw}) patches={patches.shape[0]} vtokens={vision_prefix.shape[0]} top1={top1}")


if __name__ == "__main__":
    root = Path(r"C:\Users\pmand\Documents\Codex\qtensor-ocr")
    raw_dir = root / "models" / "openthai22_markdown_raw"
    prompt_ids = export_qtok(raw_dir, root / "models" / "openthai22_markdown.qtok")
    export_qmd1(raw_dir, root / "models" / "openthai22_markdown_q4.qocrmd")
    write_verify_ref_md(raw_dir, root / "test_data" / "recruit_p1.png", prompt_ids, root / "models" / "verify_md_ref.bin")
