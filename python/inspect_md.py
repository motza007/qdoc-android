import json
import struct
from pathlib import Path

raw_dir = Path(r"C:\Users\pmand\Documents\Codex\qtensor-ocr\models\openthai22_markdown_raw")
p = raw_dir / "model.safetensors"
with open(p, "rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hlen).decode("utf-8"))

keys = sorted(k for k in hdr.keys() if k != "__metadata__")
print("Total tensors:", len(keys))
for k in keys:
    if any(x in k for x in [".blocks.0.", ".blocks.26.", ".layers.0.", ".layers.9."]) or (
        ".blocks." not in k and ".layers." not in k
    ):
        print(f"  {k:75s} {hdr[k]['dtype']:4s} {hdr[k]['shape']}")

tj = json.loads((raw_dir / "tokenizer.json").read_text(encoding="utf-8"))
model = tj.get("model", {})
print("Tokenizer model type:", model.get("type"), "vocab_len:", len(model.get("vocab", {})), "added:", len(tj.get("added_tokens", [])))
print("Normalizer:", tj.get("normalizer"))
print("PreTokenizer:", tj.get("pre_tokenizer"))
print("Decoder:", tj.get("decoder"))
for item in tj.get("added_tokens", [])[:25]:
    print("  added:", item["id"], repr(item["content"]))

prompt_toks = ["</s>", "<s>", "<predict_bbox>", "<predict_classes>", "<output_markdown>", "<predict_text_in_pic>"]
added_map = {item["content"]: item["id"] for item in tj.get("added_tokens", [])}
vocab = model.get("vocab", {})
if isinstance(vocab, dict):
    print("Prompt token IDs:", [added_map.get(t, vocab.get(t, -1)) for t in prompt_toks])
else:
    vmap = {v[0]: i for i, v in enumerate(vocab)}
    print("Prompt token IDs:", [added_map.get(t, vmap.get(t, -1)) for t in prompt_toks])

for m in ["timm", "transformers", "tokenizers"]:
    try:
        mod = __import__(m)
        print(m, "OK", getattr(mod, "__version__", "?"))
    except Exception:
        print(m, "MISSING")
