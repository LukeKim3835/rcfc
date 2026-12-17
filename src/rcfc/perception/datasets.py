"""Evaluation sets for cat detection, stored as small JSON manifests.

A manifest lists images (relative to ``image_root``, which is relative to the manifest
file) with their cat boxes. Images themselves are downloaded by
``tools/build_detection_eval_sets.py`` and are never committed (data/ is git-ignored).

Each image has a ``tag``:

* ``cat``            at least one annotated cat;
* ``hard_negative``  no cat, but something easily confused with one (COCO: a dog;
                     Open Images: a human verifier rejected the label "Cat");
* ``negative``       a random image without a cat annotation.

Boxes are ``[x1, y1, x2, y2]`` in pixels, or in [0, 1] when ``box_units`` is
``"normalized"`` (Open Images). ``ignore`` boxes are crowd/group-of/depiction regions.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

COCO_CAT_CATEGORY_ID = 17  # original COCO category id (the 80-class index is 15)
COCO_DOG_CATEGORY_ID = 18
OPEN_IMAGES_CAT = "/m/01yrx"
OPEN_IMAGES_DOG = "/m/0bt9lr"

Tag = Literal["cat", "hard_negative", "negative"]


@dataclass
class EvalImage:
    file: str
    tag: Tag
    boxes: list[list[float]] = field(default_factory=list)
    ignore: list[list[float]] = field(default_factory=list)
    url: str | None = None

    def boxes_px(self, units: str, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        scale = np.array([width, height, width, height], float) if units == "normalized" else 1
        gt = np.asarray(self.boxes, float).reshape(-1, 4) * scale
        ign = np.asarray(self.ignore, float).reshape(-1, 4) * scale
        return gt, ign


@dataclass
class EvalSet:
    name: str
    description: str
    image_root: str
    box_units: Literal["pixels", "normalized"]
    images: list[EvalImage]
    path: Path | None = None

    @property
    def root(self) -> Path:
        base = self.path.parent if self.path is not None else Path(".")
        return base / self.image_root

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = defaultdict(int)
        for img in self.images:
            out[img.tag] += 1
        out["cat_boxes"] = sum(len(img.boxes) for img in self.images)
        return dict(out)

    def save(self, path: Path) -> None:
        data = {
            "name": self.name,
            "description": self.description,
            "image_root": self.image_root,
            "box_units": self.box_units,
            "images": [
                {k: v for k, v in vars(img).items() if v not in (None, [])} | {"tag": img.tag}
                for img in self.images
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        self.path = path

    @classmethod
    def load(cls, path: Path) -> EvalSet:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        images = [EvalImage(**img) for img in data["images"]]
        return cls(
            data["name"],
            data["description"],
            data["image_root"],
            data["box_units"],
            images,
            Path(path),
        )


def coco_cat_set(
    instances: Mapping[str, Any],
    *,
    num_negatives: int,
    num_hard_negatives: int,
    seed: int = 0,
    image_root: str = "images",
) -> EvalSet:
    """Every COCO image with a cat, plus seeded samples of dog-only and other images."""
    by_image: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for ann in instances["annotations"]:
        by_image[ann["image_id"]].append(ann)

    cats, dogs, others = [], [], []
    for img in sorted(instances["images"], key=lambda i: i["id"]):
        anns = by_image.get(img["id"], [])
        cat_anns = [a for a in anns if a["category_id"] == COCO_CAT_CATEGORY_ID]
        if cat_anns:
            boxes = [_xywh_to_xyxy(a["bbox"]) for a in cat_anns if not a.get("iscrowd")]
            ignore = [_xywh_to_xyxy(a["bbox"]) for a in cat_anns if a.get("iscrowd")]
            cats.append(EvalImage(img["file_name"], "cat", boxes, ignore))
        elif any(a["category_id"] == COCO_DOG_CATEGORY_ID for a in anns):
            dogs.append(EvalImage(img["file_name"], "hard_negative"))
        else:
            others.append(EvalImage(img["file_name"], "negative"))

    rng = random.Random(seed)
    images = (
        cats
        + rng.sample(dogs, min(num_hard_negatives, len(dogs)))
        + rng.sample(others, min(num_negatives, len(others)))
    )
    return EvalSet(
        "coco-val2017-cat",
        "COCO val2017: all images with a cat, plus seeded samples of images with a dog "
        f"and no cat (hard negatives) and of other images (seed {seed}). Note: COCO-"
        "pretrained YOLO models were trained on COCO train2017, the same distribution.",
        image_root,
        "pixels",
        images,
    )


def _xywh_to_xyxy(b: Iterable[float]) -> list[float]:
    x, y, w, h = (float(v) for v in b)
    return [x, y, x + w, y + h]


def open_images_cat_set(
    bbox_rows: Iterable[Mapping[str, str]],
    label_rows: Iterable[Mapping[str, str]],
    *,
    num_positives: int | None,
    num_negatives: int,
    seed: int = 0,
    split: str = "validation",
    image_root: str = "images",
) -> EvalSet:
    """Open Images cats (boxes), verified "no cat" images, and random other images.

    Random negatives are images whose labels do not include Cat at all; Open Images does
    not guarantee those are cat-free, so false alarms there deserve a look.
    """
    cat_boxes: dict[str, list[list[float]]] = defaultdict(list)
    cat_ignore: dict[str, list[list[float]]] = defaultdict(list)
    all_images: set[str] = set()
    for row in bbox_rows:
        image_id = row["ImageID"]
        all_images.add(image_id)
        if row["LabelName"] != OPEN_IMAGES_CAT:
            continue
        box = [float(row[k]) for k in ("XMin", "YMin", "XMax", "YMax")]
        if row.get("IsGroupOf") == "1" or row.get("IsDepiction") == "1":
            cat_ignore[image_id].append(box)
        else:
            cat_boxes[image_id].append(box)

    rejected, mentions_cat = set(), set()
    for row in label_rows:
        if row["LabelName"] == OPEN_IMAGES_CAT:
            mentions_cat.add(row["ImageID"])
            if row["Confidence"] == "0":
                rejected.add(row["ImageID"])
        all_images.add(row["ImageID"])

    rng = random.Random(seed)
    positives = sorted(set(cat_boxes) | set(cat_ignore))
    if num_positives is not None and num_positives < len(positives):
        positives = sorted(rng.sample(positives, num_positives))
    hard = sorted(rejected - set(positives) - set(cat_boxes) - set(cat_ignore))
    pool = sorted(all_images - mentions_cat - set(cat_boxes) - set(cat_ignore))
    negatives = sorted(rng.sample(pool, min(num_negatives, len(pool))))

    def url(image_id: str) -> str:
        return f"https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"

    images = (
        [
            EvalImage(f"{i}.jpg", "cat", cat_boxes.get(i, []), cat_ignore.get(i, []), url(i))
            for i in positives
        ]
        + [EvalImage(f"{i}.jpg", "hard_negative", url=url(i)) for i in hard]
        + [EvalImage(f"{i}.jpg", "negative", url=url(i)) for i in negatives]
    )
    return EvalSet(
        f"openimages-{split}-cat",
        f"Open Images V7 {split}: images with a Cat box (group-of and depiction boxes "
        "ignored), images where a human verifier rejected the label Cat (hard negatives), "
        f"and a seeded sample of images never labelled Cat (seed {seed}). Not part of "
        "the COCO training data.",
        image_root,
        "normalized",
        images,
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
