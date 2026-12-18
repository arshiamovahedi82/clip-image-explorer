"""Evaluation: clustering quality (Food-101 w/ labels) and text->image retrieval (COCO val2017).

Usage:
    # 1) embeddings first
    python -m src.embed --model clip-vit-b32 --meta data/food101/metadata.csv --tag food101
    python -m src.embed --model clip-vit-b32 --meta data/coco/images.csv        --tag coco   # see coco_meta below

    # 2) evaluate
    python -m src.evaluate cluster   --models clip-vit-b32 siglip2 dinov2
    python -m src.evaluate retrieval --models clip-vit-b32 clip-vit-l14 siglip2
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .cluster import cluster as run_cluster
from .cluster import reduce
from .embed import Encoder
from .search import build_index
from .utils import load_config, set_seed


def eval_clustering(cfg, models, tag="food101"):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

    set_seed(cfg["seed"])
    rows = []
    for m in models:
        emb_dir = Path(cfg["paths"]["embeddings_dir"])
        emb = np.load(emb_dir / f"{tag}_{m}.npy")
        meta = pd.read_csv(emb_dir / f"{tag}_{m}_meta.csv")
        y = pd.factorize(meta["label"])[0]
        k = len(set(y))
        z = reduce(emb, cfg["umap"]["n_components_cluster"], cfg)
        for algo in ["hdbscan", "kmeans", "gmm"]:
            pred = run_cluster(z, algo, cfg, k=k)
            mask = pred != -1  # score HDBSCAN on non-noise points, report coverage
            sil = silhouette_score(z[mask], pred[mask]) if len(set(pred[mask])) > 1 else float("nan")
            rows.append(
                {
                    "model": m,
                    "algo": algo,
                    "n_clusters": len(set(pred)) - (1 if -1 in pred else 0),
                    "coverage": round(float(mask.mean()), 3),
                    "NMI": round(normalized_mutual_info_score(y[mask], pred[mask]), 4),
                    "ARI": round(adjusted_rand_score(y[mask], pred[mask]), 4),
                    "silhouette": round(float(sil), 4),
                }
            )
            print(rows[-1])
    df = pd.DataFrame(rows)
    out = Path(cfg["paths"]["results_dir"]) / "eval_clustering.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


def coco_images_meta(cfg) -> Path:
    """Build data/coco/images.csv (one row per val2017 image) for embedding."""
    caps = pd.read_csv("data/coco/captions.csv")
    imgs = caps.drop_duplicates("file_name")[["image_id", "file_name"]].copy()
    imgs["path"] = "data/coco/val2017/" + imgs["file_name"]
    out = Path("data/coco/images.csv")
    imgs.to_csv(out, index=False)
    return out


def eval_retrieval(cfg, models, tag="coco", ks=(1, 5, 10)):
    caps = pd.read_csv("data/coco/captions.csv")
    rows = []
    for m in models:
        emb_dir = Path(cfg["paths"]["embeddings_dir"])
        emb = np.load(emb_dir / f"{tag}_{m}.npy")
        meta = pd.read_csv(emb_dir / f"{tag}_{m}_meta.csv")
        pos = {fn: i for i, fn in enumerate(meta["file_name"])}
        caps_m = caps[caps["file_name"].isin(pos)]
        enc = Encoder(m, fp16=cfg["embedding"]["fp16"])

        texts = caps_m["caption"].tolist()
        t_emb = np.concatenate(
            [enc.encode_text(texts[i : i + 256]) for i in range(0, len(texts), 256)]
        )
        gt = np.array([pos[f] for f in caps_m["file_name"]])

        for kind in ["flat", "hnsw"]:
            index = build_index(emb, kind)
            t0 = time.perf_counter()
            _, idx = index.search(t_emb.astype(np.float32), max(ks))
            ms = (time.perf_counter() - t0) / len(texts) * 1000
            row = {"model": m, "index": kind, "ms_per_query": round(ms, 3)}
            for k in ks:
                row[f"R@{k}"] = round(float((idx[:, :k] == gt[:, None]).any(1).mean()) * 100, 2)
            rows.append(row)
            print(row)
    df = pd.DataFrame(rows)
    out = Path(cfg["paths"]["results_dir"]) / "eval_retrieval.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["cluster", "retrieval", "coco_meta"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="+", default=["clip-vit-b32"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.task == "cluster":
        eval_clustering(cfg, a.models)
    elif a.task == "retrieval":
        eval_retrieval(cfg, a.models)
    else:
        print("Wrote", coco_images_meta(cfg))
