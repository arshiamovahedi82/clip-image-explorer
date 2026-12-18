# CLIP Image Explorer

**Unsupervised clustering and text-to-image search over ~15.7k photos, built on CLIP embeddings.**

Given a pile of unlabeled images, this project (1) discovers groups of similar images, (2) names each group automatically, and (3) lets you search the collection with free text or with another image.

![Cluster map](assets/cluster_map.png)
![Cluster gallery](assets/gallery.png)
![Text search](assets/text_search.png)
![Image search](assets/image_search.png)

## Pipeline

```
images ──► OpenCLIP ViT-B/32 ──► L2-normalised 512-d embeddings
                                       │
          ┌────────────────────────────┼───────────────────────────┐
          ▼                            ▼                           ▼
 UMAP (10-d) ► HDBSCAN        FAISS index (flat / HNSW)     UMAP (2-d) for the map
          │                            │
 zero-shot cluster names      text→image & image→image search
          └──────────────► Gradio demo (map · gallery · search)
```

## What was run

| Item          | Setting                                                                        |
| ------------- | ------------------------------------------------------------------------------ |
| Data          | Unsplash Lite, 15,684 photos successfully downloaded (resized to width 640)    |
| Encoder       | OpenCLIP ViT-B/32 (OpenAI weights), L2-normalised                              |
| Reduction     | UMAP, 10-d for clustering, 2-d for the map (cosine, `n_neighbors=30`, seed 42) |
| Clustering    | HDBSCAN, `min_cluster_size=40`, `min_samples=10`                               |
| Cluster names | zero-shot: nearest phrase from `configs/vocab.txt` to the cluster centroid     |
| Hardware      | CPU only (embedding 15.7k images took ~17 min)                                 |

**Result on Unsplash:** 68 clusters, 30.7% of images labelled as noise (they fit no dense group).
A first run on a 974-image subset (`min_cluster_size=10`) gave 19 clusters / 17.8% noise.

## Evaluation: text → image retrieval (COCO val2017)

5,000 images, 25,000 captions, each caption is a query and the target is its own image.

| Encoder       | Index              | R@1   | R@5   | R@10  |
| ------------- | ------------------ | ----- | ----- | ----- |
| CLIP ViT-B/32 | FAISS Flat (exact) | 30.36 | 54.78 | 66.09 |
| CLIP ViT-B/32 | FAISS HNSW         | 30.21 | 54.48 | 65.73 |

Notes

- Search time per query was ~0.03 ms for both indexes, but this measures only the index lookup (not text encoding), and at 5k vectors HNSW gives no speed-up. The difference only matters at much larger scales.
- Only ViT-B/32 has been evaluated so far.

## Not done yet / limitations

- Clustering quality has **not** been scored against ground-truth labels (the Food-101 benchmark in `src/evaluate.py` has not been run), so cluster quality was judged by visual inspection of the gallery only.
- Other encoders (`clip-vit-l14`, `siglip2`, `dinov2`) are implemented in `src/embed.py` but were not compared.
- VLM-based cluster naming (`--method vlm`) is implemented but was not run.
- Persian queries were not evaluated; original CLIP is English-centric.
- HDBSCAN leaves ~31% of photos as noise; no parameter sweep has been done yet.

## Setup

```bash
git clone https://github.com/<your-username>/clip-image-explorer.git
cd clip-image-explorer
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate

# CPU:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# NVIDIA RTX 50-series needs a CUDA 12.8 build instead:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Run

```bash
# 1. data: download Unsplash Lite from https://unsplash.com/data, unzip into data/unsplash/
python scripts/download_data.py unsplash --max-images 25000 --workers 3

# 2. embeddings, clustering, names
python -m src.embed   --model clip-vit-b32
python -m src.cluster --model clip-vit-b32 --algo hdbscan
python -m src.label   --model clip-vit-b32 --algo hdbscan --method zeroshot

# 3. search from the CLI, or launch the demo
python -m src.search --model clip-vit-b32 --query "sunset over the sea with a boat"
python app.py --model clip-vit-b32
```

Retrieval benchmark:

```bash
python scripts/download_data.py coco          # ~1 GB, resumable
python -m src.evaluate coco_meta
python -m src.embed --model clip-vit-b32 --meta data/coco/images.csv --tag coco
python -m src.evaluate retrieval --models clip-vit-b32
```

## Repository layout

```
├── app.py                  Gradio demo (cluster map, gallery, text/image search)
├── configs/default.yaml    hyper-parameters
├── configs/vocab.txt       candidate phrases for zero-shot cluster naming
├── scripts/download_data.py
├── src/
│   ├── embed.py            encoders + embedding extraction
│   ├── cluster.py          UMAP + HDBSCAN / KMeans / GMM
│   ├── label.py            zero-shot and VLM cluster naming
│   ├── search.py           FAISS text→image / image→image search
│   └── evaluate.py         clustering and retrieval benchmarks
└── results/                eval_retrieval.csv, cluster assignments, cluster names
```

## Notes

- Images are not stored in the repo; respect the licenses of the datasets you download (Unsplash, COCO).
- Runs are seeded (`seed` in the config). UMAP is single-threaded when seeded.

## License

MIT for the code. Datasets keep their own licenses.
