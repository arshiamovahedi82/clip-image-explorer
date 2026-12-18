"""Unified image/text encoders (OpenCLIP, SigLIP 2, DINOv2) + embedding extraction CLI.

Usage:
    python -m src.embed --config configs/default.yaml --model clip-vit-b32
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .utils import ensure_dir, load_config, set_seed

# key -> (backend, model name, pretrained tag / None)
MODELS = {
    "clip-vit-b32": ("open_clip", "ViT-B-32-quickgelu", "openai"),
    "clip-vit-l14": ("open_clip", "ViT-B-32-quickgelu", "openai"),
    "mclip-xlmr-b32": ("open_clip", "xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k"),  # multilingual text tower
    "siglip2": ("hf_siglip", "google/siglip2-base-patch16-224", None),
    "dinov2": ("hf_dino", "facebook/dinov2-base", None),  # image-only
}


class Encoder:
    def __init__(self, key: str, device: str = None, fp16: bool = True):
        self.key = key
        self.backend, self.name, self.pretrained = MODELS[key]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if (fp16 and self.device == "cuda") else torch.float32
        self.has_text = self.backend != "hf_dino"
        self._load()

    # ---------------------------------------------------------------- loading
    def _load(self):
        if self.backend == "open_clip":
            import open_clip

            model, _, preprocess = open_clip.create_model_and_transforms(
                self.name, pretrained=self.pretrained
            )
            self.model = model.to(self.device).eval()
            if self.dtype == torch.float16:
                self.model = self.model.half()
            self.preprocess = preprocess
            self.tokenizer = open_clip.get_tokenizer(self.name)
        elif self.backend == "hf_siglip":
            from transformers import AutoModel, AutoProcessor

            self.model = (
                AutoModel.from_pretrained(self.name, torch_dtype=self.dtype).to(self.device).eval()
            )
            self.processor = AutoProcessor.from_pretrained(self.name)
            self.preprocess = lambda im: self.processor(images=im, return_tensors="pt")[
                "pixel_values"
            ][0]
        elif self.backend == "hf_dino":
            from transformers import AutoImageProcessor, AutoModel

            self.model = (
                AutoModel.from_pretrained(self.name, torch_dtype=self.dtype).to(self.device).eval()
            )
            self.processor = AutoImageProcessor.from_pretrained(self.name)
            self.preprocess = lambda im: self.processor(images=im, return_tensors="pt")[
                "pixel_values"
            ][0]

    # --------------------------------------------------------------- encoding
    @torch.no_grad()
    def encode_images(self, pixel_values: torch.Tensor) -> np.ndarray:
        x = pixel_values.to(self.device, dtype=self.dtype)
        if self.backend == "open_clip":
            f = self.model.encode_image(x)
        elif self.backend == "hf_siglip":
            f = self.model.get_image_features(pixel_values=x)
        else:  # DINOv2: CLS token
            f = self.model(pixel_values=x).last_hidden_state[:, 0]
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        return f.cpu().numpy()

    @torch.no_grad()
    def encode_text(self, texts: list) -> np.ndarray:
        if not self.has_text:
            raise ValueError(f"{self.key} has no text tower")
        if self.backend == "open_clip":
            tok = self.tokenizer(texts).to(self.device)
            f = self.model.encode_text(tok)
        else:  # siglip2 expects fixed-length padding
            inp = self.processor(
                text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
            ).to(self.device)
            f = self.model.get_text_features(**inp)
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        return f.cpu().numpy()


class ImageDataset(Dataset):
    def __init__(self, paths, preprocess, root):
        self.paths, self.preprocess, self.root = paths, preprocess, Path(root)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.root / self.paths[i]).convert("RGB")
            return self.preprocess(img), i
        except Exception:
            return None


def _collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None, None
    xs, idx = zip(*batch)
    return torch.stack(xs), torch.tensor(idx)


def extract(cfg: dict, model_key: str, meta_csv: str = None, tag: str = "unsplash") -> Path:
    set_seed(cfg["seed"])
    root = Path(".")
    meta = pd.read_csv(meta_csv or cfg["paths"]["meta_csv"])
    enc = Encoder(model_key, fp16=cfg["embedding"]["fp16"])
    ds = ImageDataset(meta["path"].tolist(), enc.preprocess, root)
    dl = DataLoader(
        ds,
        batch_size=cfg["embedding"]["batch_size"],
        num_workers=cfg["embedding"]["num_workers"],
        collate_fn=_collate,
    )
    feats, ok_idx = [], []
    for x, idx in tqdm(dl, desc=f"Embedding [{model_key}]"):
        if x is None:
            continue
        feats.append(enc.encode_images(x))
        ok_idx.append(idx.numpy())
    feats = np.concatenate(feats)
    ok_idx = np.concatenate(ok_idx)

    out_dir = ensure_dir(Path(cfg["paths"]["embeddings_dir"]))
    np.save(out_dir / f"{tag}_{model_key}.npy", feats.astype(np.float32))
    meta.iloc[ok_idx].reset_index(drop=True).to_csv(out_dir / f"{tag}_{model_key}_meta.csv", index=False)
    print(f"Saved {feats.shape} -> {out_dir / f'{tag}_{model_key}.npy'}")
    return out_dir / f"{tag}_{model_key}.npy"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default=None, choices=list(MODELS))
    ap.add_argument("--meta", default=None, help="override metadata csv (e.g. data/food101/metadata.csv)")
    ap.add_argument("--tag", default="unsplash")
    a = ap.parse_args()
    cfg = load_config(a.config)
    extract(cfg, a.model or cfg["embedding"]["model"], a.meta, a.tag)
