"""FAISS-based semantic search (text->image and image->image).

Usage:
    python -m src.search --model clip-vit-b32 --query "sunset over the sea with a boat"
"""
import argparse
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .embed import Encoder
from .utils import load_config


def build_index(emb: np.ndarray, kind: str = "flat") -> faiss.Index:
    """Cosine similarity == inner product on L2-normalised vectors."""
    d = emb.shape[1]
    if kind == "hnsw":
        index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64
    else:
        index = faiss.IndexFlatIP(d)
    index.add(np.ascontiguousarray(emb, dtype=np.float32))
    return index


class Searcher:
    def __init__(self, cfg: dict, model: str, tag: str = "unsplash", encoder: Encoder = None):
        emb_dir = Path(cfg["paths"]["embeddings_dir"])
        self.emb = np.load(emb_dir / f"{tag}_{model}.npy")
        self.meta = pd.read_csv(emb_dir / f"{tag}_{model}_meta.csv")
        self.index = build_index(self.emb, cfg["search"]["index"])
        self.enc = encoder or Encoder(model, fp16=cfg["embedding"]["fp16"])

    def _query(self, vec: np.ndarray, k: int):
        scores, idx = self.index.search(vec.astype(np.float32), k)
        out = self.meta.iloc[idx[0]].copy()
        out["score"] = scores[0]
        return out

    def by_text(self, text: str, k: int = 12) -> pd.DataFrame:
        return self._query(self.enc.encode_text([text]), k)

    def by_image(self, image: Image.Image, k: int = 12) -> pd.DataFrame:
        x = self.enc.preprocess(image.convert("RGB")).unsqueeze(0)
        return self._query(self.enc.encode_images(x), k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--query", required=True)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    cfg = load_config(a.config)
    s = Searcher(cfg, a.model or cfg["embedding"]["model"])
    print(s.by_text(a.query, a.k)[["path", "score"]].to_string(index=False))
