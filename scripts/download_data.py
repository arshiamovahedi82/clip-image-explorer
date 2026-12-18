"""Download datasets used by the project.

Usage
-----
Unsplash Lite (main dataset)
    Download the Lite zip from https://unsplash.com/data, unzip into data/unsplash/
    so that data/unsplash/photos.tsv000 exists, then:
    python scripts/download_data.py unsplash --max-images 25000 --workers 3

COCO val2017 (text->image retrieval benchmark) - resumable
    python scripts/download_data.py coco

Food-101 subset (clustering benchmark with labels; downloads the full ~5 GB archive)
    python scripts/download_data.py food101 --per-class 50

Images are NOT committed to the repo (see .gitignore); this script re-creates them.
"""
import argparse
import csv
import io
import json
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


# ----------------------------------------------------------------- Unsplash
def _fetch_resize(url, out, width=640, timeout=20, retries=2):
    """Returns (ok, reason)."""
    if out.exists():
        return True, "cached"
    reason = "unknown"
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 429:
                reason = "HTTP 429 (rate limited)"
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code != 200:
                return False, f"HTTP {r.status_code}"
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            if img.width > width:
                img = img.resize((width, int(img.height * width / img.width)), Image.LANCZOS)
            img.save(out, "JPEG", quality=90)
            return True, "ok"
        except Exception as e:
            reason = type(e).__name__
            time.sleep(2 * (attempt + 1))
    return False, reason


def unsplash(max_images, workers):
    tsv = DATA / "unsplash" / "photos.tsv000"
    if not tsv.exists():
        raise SystemExit(
            f"{tsv} not found. Download the Unsplash Lite dataset from "
            "https://unsplash.com/data and unzip it into data/unsplash/ first."
        )
    df = pd.read_csv(tsv, sep="\t", header=0, low_memory=False).head(max_images)
    img_dir = DATA / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows, reasons, fail_streak = [], Counter(), 0
    ex = ThreadPoolExecutor(max_workers=workers)
    jobs = {}
    for _, row in df.iterrows():
        pid = row["photo_id"]
        url = f"{row['photo_image_url']}?w=640"
        jobs[ex.submit(_fetch_resize, url, img_dir / f"{pid}.jpg")] = row
    try:
        for fut in tqdm(as_completed(jobs), total=len(jobs), desc="Downloading"):
            ok, why = fut.result()
            reasons[why] += 1
            if ok:
                r = jobs[fut]
                rows.append({
                    "id": r["photo_id"],
                    "path": f"data/images/{r['photo_id']}.jpg",
                    "description": r.get("photo_description", ""),
                    "ai_description": r.get("ai_description", ""),
                })
                if why != "cached":
                    fail_streak = 0
            elif why != "cached":
                fail_streak += 1
            if fail_streak >= 50:
                ex.shutdown(wait=False, cancel_futures=True)
                print(f"\nSTOPPED: 50 downloads in a row failed. Reasons so far: {dict(reasons)}")
                print("Check your VPN / wait a few minutes, then re-run (finished files are kept).")
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    if rows:
        pd.DataFrame(rows).to_csv(DATA / "metadata.csv", index=False)
    print(f"Saved {len(rows)} images. Outcome counts: {dict(reasons)}")


# --------------------------------------------------------------------- COCO
def _download_resumable(url, dst, max_tries=50, chunk=1 << 20):
    dst.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, timeout=30, allow_redirects=True)
    total = int(head.headers.get("content-length", 0))
    for attempt in range(max_tries):
        have = dst.stat().st_size if dst.exists() else 0
        if total and have == total:
            return
        if total and have > total:  # corrupt leftover
            dst.unlink()
            have = 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                if r.status_code == 200 and have:  # server ignored Range -> start over
                    dst.unlink()
                    have = 0
                elif r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                mode = "ab" if (have and r.status_code == 206) else "wb"
                with open(dst, mode) as f, tqdm(
                    total=total, initial=have, unit="B", unit_scale=True, desc=dst.name
                ) as bar:
                    for part in r.iter_content(chunk):
                        f.write(part)
                        bar.update(len(part))
        except Exception as e:
            kept = dst.stat().st_size if dst.exists() else 0
            print(f"\n[{type(e).__name__}] retry {attempt + 1}/{max_tries} in 5s ({kept}/{total} bytes kept)")
            time.sleep(5)
    size = dst.stat().st_size if dst.exists() else 0
    if not total or size != total:
        raise SystemExit(f"Download of {dst.name} incomplete ({size}/{total}). Re-run to continue.")


def coco(workers):
    out = DATA / "coco"
    out.mkdir(parents=True, exist_ok=True)
    for name, url in {
        "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
        "annotations_trainval2017.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    }.items():
        dst = out / name
        _download_resumable(url, dst)
        if not zipfile.is_zipfile(dst):
            dst.unlink()
            raise SystemExit(f"{name} was corrupt and has been deleted. Re-run to download it again.")
        with zipfile.ZipFile(dst) as z:
            z.extractall(out)

    ann = json.load(open(out / "annotations" / "captions_val2017.json", encoding="utf-8"))
    id2file = {im["id"]: im["file_name"] for im in ann["images"]}
    with open(out / "captions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "file_name", "caption"])
        for a in ann["annotations"]:
            w.writerow([a["image_id"], id2file[a["image_id"]], a["caption"].strip()])
    print("COCO ready in", out)


# ----------------------------------------------------------------- Food-101
def food101(per_class):
    from torchvision.datasets import Food101

    out = DATA / "food101"
    ds = Food101(root=str(out), split="test", download=True)
    img_dir = out / "subset"
    img_dir.mkdir(parents=True, exist_ok=True)
    counts, rows = {}, []
    for i in tqdm(range(len(ds)), desc="Food-101 subset"):
        img, label = ds[i]
        if counts.get(label, 0) >= per_class:
            continue
        counts[label] = counts.get(label, 0) + 1
        p = img_dir / f"{i}.jpg"
        img.convert("RGB").resize((384, 384)).save(p, "JPEG", quality=90)
        rows.append({"id": i, "path": f"data/food101/subset/{i}.jpg", "label": ds.classes[label]})
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
    print(f"Food-101 subset: {len(rows)} images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["unsplash", "coco", "food101"])
    ap.add_argument("--max-images", type=int, default=25000)
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.dataset == "unsplash":
        unsplash(a.max_images, a.workers)
    elif a.dataset == "coco":
        coco(a.workers)
    else:
        food101(a.per_class)