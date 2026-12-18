"""Dimensionality reduction (UMAP) + clustering (HDBSCAN / KMeans / GMM).

Usage:
    python -m src.cluster --model clip-vit-b32 --algo hdbscan
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import ensure_dir, load_config, set_seed


def reduce(emb: np.ndarray, n_components: int, cfg: dict) -> np.ndarray:
    import umap

    u = cfg["umap"]
    return umap.UMAP(
        n_components=n_components,
        n_neighbors=u["n_neighbors"],
        min_dist=u["min_dist"] if n_components > 2 else 0.1,
        metric=u["metric"],
        random_state=cfg["seed"],
    ).fit_transform(emb)


def cluster(z: np.ndarray, algo: str, cfg: dict, k: int = 30) -> np.ndarray:
    if algo == "hdbscan":
        import hdbscan

        h = cfg["hdbscan"]
        return hdbscan.HDBSCAN(
            min_cluster_size=h["min_cluster_size"],
            min_samples=h["min_samples"],
            cluster_selection_method="eom",
        ).fit_predict(z)
    if algo == "kmeans":
        from sklearn.cluster import KMeans

        return KMeans(n_clusters=k, n_init=10, random_state=cfg["seed"]).fit_predict(z)
    if algo == "gmm":
        from sklearn.mixture import GaussianMixture

        return GaussianMixture(n_components=k, random_state=cfg["seed"]).fit(z).predict(z)
    raise ValueError(algo)


def run(cfg: dict, model: str, algo: str = "hdbscan", tag: str = "unsplash", k: int = 30) -> Path:
    set_seed(cfg["seed"])
    emb_dir = Path(cfg["paths"]["embeddings_dir"])
    emb = np.load(emb_dir / f"{tag}_{model}.npy")
    meta = pd.read_csv(emb_dir / f"{tag}_{model}_meta.csv")

    z_cluster = reduce(emb, cfg["umap"]["n_components_cluster"], cfg)
    z_vis = reduce(emb, cfg["umap"]["n_components_vis"], cfg)
    labels = cluster(z_cluster, algo, cfg, k=k)

    meta["cluster"] = labels
    meta["x"], meta["y"] = z_vis[:, 0], z_vis[:, 1]
    out = ensure_dir(cfg["paths"]["results_dir"]) / f"clusters_{tag}_{model}_{algo}.csv"
    meta.to_csv(out, index=False)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise = float((labels == -1).mean()) * 100
    print(f"{algo}: {n_clusters} clusters, {noise:.1f}% noise -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--algo", default="hdbscan", choices=["hdbscan", "kmeans", "gmm"])
    ap.add_argument("--tag", default="unsplash")
    ap.add_argument("--k", type=int, default=30, help="n_clusters for kmeans/gmm")
    a = ap.parse_args()
    cfg = load_config(a.config)
    run(cfg, a.model or cfg["embedding"]["model"], a.algo, a.tag, a.k)
