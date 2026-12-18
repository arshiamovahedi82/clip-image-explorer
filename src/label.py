"""Automatic cluster naming.

Two strategies:
  * zero-shot : compare each cluster centroid with text embeddings of a vocabulary (CLIP/SigLIP)
  * vlm       : send representative images to a vision-language model (optional; needs ANTHROPIC_API_KEY)

Usage:
    python -m src.label --model clip-vit-b32 --algo hdbscan --method zeroshot
    python -m src.label --model clip-vit-b32 --algo hdbscan --method vlm
"""
import argparse
import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .embed import Encoder
from .utils import load_config


def representatives(emb: np.ndarray, mask: np.ndarray, n: int = 6) -> np.ndarray:
    idx = np.where(mask)[0]
    centroid = emb[idx].mean(0)
    centroid /= np.linalg.norm(centroid) + 1e-9
    order = np.argsort(-(emb[idx] @ centroid))
    return idx[order[:n]]


def zeroshot(cfg, model, tag, algo, vocab_path="configs/vocab.txt", top=3) -> dict:
    emb_dir = Path(cfg["paths"]["embeddings_dir"])
    emb = np.load(emb_dir / f"{tag}_{model}.npy")
    df = pd.read_csv(Path(cfg["paths"]["results_dir"]) / f"clusters_{tag}_{model}_{algo}.csv")
    vocab = [l.strip() for l in open(vocab_path, encoding="utf-8") if l.strip()]

    enc = Encoder(model, fp16=cfg["embedding"]["fp16"])
    txt = enc.encode_text([f"a photo of {v}" for v in vocab])

    labels = {}
    for c in sorted(df["cluster"].unique()):
        if c == -1:
            continue
        mask = (df["cluster"] == c).values
        cen = emb[mask].mean(0)
        cen /= np.linalg.norm(cen) + 1e-9
        sims = txt @ cen
        best = np.argsort(-sims)[:top]
        labels[int(c)] = {
            "name": vocab[best[0]],
            "alternatives": [vocab[i] for i in best[1:]],
            "size": int(mask.sum()),
        }
    return labels


def _b64(path: str, side: int = 384) -> str:
    img = Image.open(path).convert("RGB")
    img.thumbnail((side, side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def vlm(cfg, model, tag, algo, vlm_model, n_images=6) -> dict:
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    emb = np.load(Path(cfg["paths"]["embeddings_dir"]) / f"{tag}_{model}.npy")
    df = pd.read_csv(Path(cfg["paths"]["results_dir"]) / f"clusters_{tag}_{model}_{algo}.csv")

    labels = {}
    for c in sorted(df["cluster"].unique()):
        if c == -1:
            continue
        mask = (df["cluster"] == c).values
        reps = representatives(emb, mask, n_images)
        content = [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": _b64(df.iloc[i]["path"])},
            }
            for i in reps
        ]
        content.append(
            {
                "type": "text",
                "text": (
                    "These images are the most representative members of one visual cluster. "
                    'Reply ONLY with JSON: {"name": "<2-4 word title>", "description": "<one sentence>"}'
                ),
            }
        )
        resp = client.messages.create(
            model=vlm_model, max_tokens=200, messages=[{"role": "user", "content": content}]
        )
        text = resp.content[0].text.strip()
        try:
            info = json.loads(text[text.index("{") : text.rindex("}") + 1])
        except Exception:
            info = {"name": text[:40], "description": ""}
        info["size"] = int(mask.sum())
        labels[int(c)] = info
        print(c, info["name"])
    return labels


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--algo", default="hdbscan")
    ap.add_argument("--tag", default="unsplash")
    ap.add_argument("--method", choices=["zeroshot", "vlm"], default="zeroshot")
    ap.add_argument("--vlm-model", default=os.environ.get("VLM_MODEL", "claude-sonnet-5-5"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    model = a.model or cfg["embedding"]["model"]

    labels = (
        zeroshot(cfg, model, a.tag, a.algo)
        if a.method == "zeroshot"
        else vlm(cfg, model, a.tag, a.algo, a.vlm_model)
    )
    out = Path(cfg["paths"]["results_dir"]) / f"labels_{a.tag}_{model}_{a.algo}_{a.method}.json"
    json.dump(labels, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("Saved", out)
