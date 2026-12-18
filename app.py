"""Interactive demo: cluster map, cluster gallery, text / image search.

Run:
    python app.py --model clip-vit-b32 --algo hdbscan
"""
import argparse
import json
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.express as px

from src.search import Searcher
from src.utils import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--model", default=None)
ap.add_argument("--algo", default="hdbscan")
ap.add_argument("--tag", default="unsplash")
ap.add_argument("--labels", default="zeroshot", help="zeroshot | vlm")
args, _ = ap.parse_known_args()

cfg = load_config(args.config)
model = args.model or cfg["embedding"]["model"]
res = Path(cfg["paths"]["results_dir"])

df = pd.read_csv(res / f"clusters_{args.tag}_{model}_{args.algo}.csv")
lab_path = res / f"labels_{args.tag}_{model}_{args.algo}_{args.labels}.json"
labels = json.load(open(lab_path, encoding="utf-8")) if lab_path.exists() else {}


def cname(c: int) -> str:
    if c == -1:
        return "noise"
    return f"{c}: {labels.get(str(c), {}).get('name', 'cluster')}"


df["cluster_name"] = df["cluster"].map(cname)
searcher = Searcher(cfg, model, args.tag)


def map_fig():
    fig = px.scatter(
        df, x="x", y="y", color="cluster_name", hover_data=["id"], opacity=0.75, height=720
    )
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(legend_title_text="cluster", xaxis_visible=False, yaxis_visible=False)
    return fig


def gallery(choice: str):
    if not choice:
        return []
    c = int(choice.split(":")[0]) if choice != "noise" else -1
    sub = df[df["cluster"] == c].sample(min(24, (df["cluster"] == c).sum()), random_state=0)
    return [(p, "") for p in sub["path"]]


def text_search(q, k):
    if not q.strip():
        return []
    r = searcher.by_text(q, int(k))
    return [(p, f"{s:.3f}") for p, s in zip(r["path"], r["score"])]


def image_search(img, k):
    if img is None:
        return []
    r = searcher.by_image(img, int(k))
    return [(p, f"{s:.3f}") for p, s in zip(r["path"], r["score"])]


choices = [cname(c) for c in sorted(df["cluster"].unique())]

with gr.Blocks(title="CLIP Image Explorer") as demo:
    gr.Markdown("# CLIP Image Explorer\nUnsupervised visual clustering + semantic search")
    with gr.Tab("Cluster map"):
        gr.Plot(map_fig())
    with gr.Tab("Cluster gallery"):
        dd = gr.Dropdown(choices, label="Cluster")
        g = gr.Gallery(columns=6, height=640)
        dd.change(gallery, dd, g)
    with gr.Tab("Text search"):
        q = gr.Textbox(label="Query", placeholder="sunset over the sea with a boat")
        k1 = gr.Slider(4, 24, value=12, step=1, label="Top-k")
        g1 = gr.Gallery(columns=6, height=640)
        q.submit(text_search, [q, k1], g1)
    with gr.Tab("Image search"):
        im = gr.Image(type="pil", label="Query image")
        k2 = gr.Slider(4, 24, value=12, step=1, label="Top-k")
        g2 = gr.Gallery(columns=6, height=640)
        im.change(image_search, [im, k2], g2)

if __name__ == "__main__":
    demo.launch()
