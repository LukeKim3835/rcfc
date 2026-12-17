"""Build the public cat-detection evaluation sets used in Milestone 3A.

Downloads (nothing is committed; everything goes under data/eval/, git-ignored):

* COCO val2017 annotations and images, from the fast.ai mirror of the official zips
  on Amazon S3 (about 1.1 GB, cached in data/downloads/). Only the selected images are
  extracted.
* Open Images V7 validation box and verified-label CSVs (Google Cloud Storage) and the
  selected images (the dataset's public Amazon S3 bucket).

Usage:
    uv run python tools/build_detection_eval_sets.py            # both sets
    uv run python tools/build_detection_eval_sets.py --only coco
    uv run rcfc eval-detect data/eval/coco-val2017-cat/manifest.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rcfc.perception.datasets import coco_cat_set, open_images_cat_set, read_csv

COCO_ANNOTATIONS = "https://s3.amazonaws.com/fast-ai-coco/annotations_trainval2017.zip"
COCO_VAL_IMAGES = "https://s3.amazonaws.com/fast-ai-coco/val2017.zip"
OI_BOXES = "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
OI_LABELS = (
    "https://storage.googleapis.com/openimages/v5/"
    "validation-annotations-human-imagelabels-boxable.csv"
)


def download(url: str, dest: Path, *, quiet: bool = False) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if not quiet:
        print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(dest)
    return dest


def build_coco(out: Path, cache: Path, args: argparse.Namespace) -> None:
    ann_zip = download(COCO_ANNOTATIONS, cache / "annotations_trainval2017.zip")
    with zipfile.ZipFile(ann_zip) as z:
        instances = json.loads(z.read("annotations/instances_val2017.json"))
    evalset = coco_cat_set(
        instances,
        num_negatives=args.negatives,
        num_hard_negatives=args.hard_negatives,
        seed=args.seed,
    )
    img_zip = download(COCO_VAL_IMAGES, cache / "val2017.zip")
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(img_zip) as z:
        for img in evalset.images:
            target = images / img.file
            if not target.exists():
                target.write_bytes(z.read(f"val2017/{img.file}"))
    evalset.save(out / "manifest.json")
    print(f"COCO: {evalset.counts()} -> {out / 'manifest.json'}")


def build_open_images(out: Path, cache: Path, args: argparse.Namespace) -> None:
    boxes = read_csv(download(OI_BOXES, cache / "oi-validation-bbox.csv"))
    labels = read_csv(download(OI_LABELS, cache / "oi-validation-labels.csv"))
    evalset = open_images_cat_set(
        boxes, labels, num_positives=None, num_negatives=args.negatives, seed=args.seed
    )
    images = out / "images"

    def fetch(img):  # type: ignore[no-untyped-def]
        try:
            download(img.url, images / img.file, quiet=True)
            return img
        except OSError as exc:
            print(f"  skipped {img.file}: {exc}", file=sys.stderr)
            return None

    with ThreadPoolExecutor(max_workers=16) as pool:
        evalset.images = [img for img in pool.map(fetch, evalset.images) if img is not None]
    evalset.save(out / "manifest.json")
    print(f"Open Images: {evalset.counts()} -> {out / 'manifest.json'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/eval", type=Path)
    parser.add_argument("--cache", default="data/downloads", type=Path)
    parser.add_argument("--only", choices=["coco", "openimages"])
    parser.add_argument("--negatives", type=int, default=300, help="random cat-free images")
    parser.add_argument(
        "--hard-negatives", type=int, default=150, help="COCO dog-without-cat images"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.only in (None, "coco"):
        build_coco(args.out / "coco-val2017-cat", args.cache, args)
    if args.only in (None, "openimages"):
        build_open_images(args.out / "openimages-validation-cat", args.cache, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
