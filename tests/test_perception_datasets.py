from pathlib import Path

import numpy as np

from rcfc.perception.datasets import (
    COCO_CAT_CATEGORY_ID,
    COCO_DOG_CATEGORY_ID,
    OPEN_IMAGES_CAT,
    EvalSet,
    coco_cat_set,
    open_images_cat_set,
)


def _coco() -> dict:
    images = [{"id": i, "file_name": f"{i:012d}.jpg"} for i in range(1, 21)]
    anns = [
        {"image_id": 1, "category_id": COCO_CAT_CATEGORY_ID, "bbox": [10, 20, 30, 40]},
        {"image_id": 1, "category_id": COCO_CAT_CATEGORY_ID, "bbox": [0, 0, 5, 5], "iscrowd": 1},
        {"image_id": 2, "category_id": COCO_DOG_CATEGORY_ID, "bbox": [0, 0, 5, 5]},
        {"image_id": 3, "category_id": COCO_DOG_CATEGORY_ID, "bbox": [0, 0, 5, 5]},
        {"image_id": 3, "category_id": COCO_CAT_CATEGORY_ID, "bbox": [1, 1, 2, 2]},
        {"image_id": 4, "category_id": 1, "bbox": [0, 0, 5, 5]},
    ]
    return {"images": images, "annotations": anns}


def test_coco_set_selects_cats_dogs_and_others() -> None:
    s = coco_cat_set(_coco(), num_negatives=5, num_hard_negatives=10, seed=1)
    cats = [i for i in s.images if i.tag == "cat"]
    assert [c.file for c in cats] == ["000000000001.jpg", "000000000003.jpg"]
    assert cats[0].boxes == [[10.0, 20.0, 40.0, 60.0]]  # xywh -> xyxy
    assert cats[0].ignore == [[0.0, 0.0, 5.0, 5.0]]  # crowd
    assert [i.file for i in s.images if i.tag == "hard_negative"] == ["000000000002.jpg"]
    assert sum(i.tag == "negative" for i in s.images) == 5
    # Seeded: same selection every time.
    again = coco_cat_set(_coco(), num_negatives=5, num_hard_negatives=10, seed=1)
    assert [i.file for i in again.images] == [i.file for i in s.images]


def test_open_images_set_and_round_trip(tmp_path: Path) -> None:
    def box(image: str, label: str, group: str = "0", depiction: str = "0") -> dict:
        return {
            "ImageID": image,
            "LabelName": label,
            "XMin": "0.1",
            "XMax": "0.5",
            "YMin": "0.2",
            "YMax": "0.6",
            "IsGroupOf": group,
            "IsDepiction": depiction,
        }

    boxes = [box("a", OPEN_IMAGES_CAT), box("b", OPEN_IMAGES_CAT, depiction="1"), box("c", "/m/x")]
    boxes += [box(f"n{i}", "/m/x") for i in range(5)]
    labels = [
        {"ImageID": "d", "LabelName": OPEN_IMAGES_CAT, "Confidence": "0"},
        {"ImageID": "e", "LabelName": OPEN_IMAGES_CAT, "Confidence": "1"},
    ]
    s = open_images_cat_set(boxes, labels, num_positives=None, num_negatives=3, seed=0)
    by_tag = {t: [i.file for i in s.images if i.tag == t] for t in ("cat", "hard_negative")}
    assert by_tag == {"cat": ["a.jpg", "b.jpg"], "hard_negative": ["d.jpg"]}
    negatives = [i.file for i in s.images if i.tag == "negative"]
    assert len(negatives) == 3
    assert "e.jpg" not in negatives  # labelled cat, never a negative
    b = next(i for i in s.images if i.file == "b.jpg")
    assert b.boxes == []
    assert len(b.ignore) == 1

    path = tmp_path / "set" / "manifest.json"
    s.save(path)
    loaded = EvalSet.load(path)
    assert loaded.root == tmp_path / "set" / "images"
    assert [vars(i) for i in loaded.images] == [vars(i) for i in s.images]
    gt, ign = loaded.images[0].boxes_px(loaded.box_units, 200, 100)
    np.testing.assert_allclose(gt, [[20, 20, 100, 60]])
    assert ign.shape == (0, 4)
