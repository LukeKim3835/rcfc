# Perception

Milestone 3A: find the cat in a camera image. Tracking and visual servoing (3B) build on
this.

## Cat detection (3A)

A pretrained Ultralytics YOLO model, used as published (no training), restricted to the
COCO class `cat` (index 15). Code: `rcfc.perception`.

| Module | What it does |
| --- | --- |
| `types` | `Detection`: pixel box `(x1, y1, x2, y2)` in OpenCV image coordinates, confidence, optional track id |
| `detector` | `YoloCatDetector.detect(frame)` / `.track(frame)`; latency of every call in `last_timing` |
| `sources` | One iterator over a webcam, a video file, or an image file/folder (OpenCV) |
| `overlay` | Boxes, labels and a status line for the live view and saved videos |
| `evaluation` | IoU matching, precision/recall/F1, AP@0.5, image-level rates, latency statistics |
| `datasets` | Evaluation-set manifests built from COCO and Open Images |
| `benchmark` | Runs a detector over a manifest and summarises accuracy and latency |

Settings live in the `[perception]` section of the config (`configs/default.toml`):
model, model folder, confidence threshold, input size, device. Official weights such as
`yolo26n.pt` are downloaded once into `data/models/` (git-ignored).

### Why a pretrained detector

COCO already contains about 4,000 annotated cats, and the robot only needs "where is the
cat in this frame". Training our own model would cost weeks and labelled data we do not
have; the evaluation below checks whether the pretrained model is good enough instead.
Fine-tuning on frames of Luke's own cat stays an option if the real-camera numbers
(to be measured) disappoint.

### Licence

Ultralytics (code and weights) is AGPL-3.0. That is fine for this public repository; it
matters if the project is ever distributed under a non-AGPL licence (still undecided,
see PROGRESS.md). The detector is behind the `Detector` protocol, so another model
(e.g. an Apache-licensed one through ONNX Runtime) can replace it without touching
callers.

## How it was evaluated

Two public evaluation sets, rebuilt by `tools/build_detection_eval_sets.py` (images are
downloaded, never committed):

* **COCO val2017**: all 184 images with a cat (202 cat boxes), 150 seeded images with a
  dog and no cat (hard negatives), 300 seeded other images. The models were trained on
  COCO train2017, i.e. the same distribution, so this is the optimistic case.
* **Open Images V7 validation**: all 345 images with a Cat box (379 boxes; group-of and
  depiction boxes are "ignore" regions), the 68 images where a human verifier rejected
  the label Cat (hard negatives), 300 seeded images never labelled Cat. Not COCO data,
  so it tests generalisation to other photographers and cameras.

Raw results (JSON, with the environment): [results/3a](results/3a).

Metrics (`rcfc.perception.evaluation`): a detection is correct when IoU >= 0.5 with an
unmatched cat box (greedy by confidence). **Precision** = correct / all detections,
**recall** = found cat boxes / all cat boxes, **AP@0.5** = area under the
precision-recall curve over all thresholds. Two robot-level rates: **cat images found**
(at least one cat box found) and **false alarms** (cat-free images with any detection).
**Latency** = wall time of the whole `detect` call (preprocessing, network,
post-processing) per image, after 5 warm-up calls; image decoding is excluded.

## Results

Measured 2026-12-17 in the cloud development container: Linux, 4 vCPU Intel Xeon
2.3 GHz, PyTorch 2.15 on **CPU only** (3 threads), input 640 px, confidence >= 0.25.
These are **not** Luke's laptop numbers; the RTX 5060 should be several times faster
(to be measured, see below). Real (not simulated) public photos, but not our camera.

| Set | Model | AP@0.5 | Precision | Recall | F1 | Cat images found | False alarms on cat-free images | Latency mean / p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COCO | yolo26n | 0.866 | 0.924 | 0.847 | 0.884 | 159/184 | 6/450 (dog 3 %, random 0.7 %) | 34 / 46 |
| COCO | yolo11n | 0.853 | 0.870 | 0.832 | 0.851 | 157/184 | 11/450 (dog 5 %, random 1.3 %) | 33 / 44 |
| COCO | yolo26s | 0.882 | 0.921 | 0.866 | 0.893 | 162/184 | 6/450 (dog 3 %, random 0.3 %) | 73 / 92 |
| Open Images | yolo26n | 0.901 | 0.886 | 0.879 | 0.882 | 315/342 | 28/371 (hard 41 %, random 0 %) | 37 / 55 |
| Open Images | yolo11n | 0.910 | 0.902 | 0.873 | 0.887 | 310/342 | 23/371 (hard 34 %, random 0 %) | 33 / 46 |
| Open Images | yolo26s | 0.932 | 0.892 | 0.918 | 0.905 | 323/342 | 25/371 (hard 35 %, random 0.3 %) | 69 / 91 |

What the numbers say:

* **Good enough to start 3B.** About 9 of 10 cat images are found and random cat-free
  images almost never trigger a detection. For a robot that looks for several seconds
  across many frames, per-image recall near 0.9 is a comfortable starting point.
* **Default: `yolo26n` at 0.25.** Same speed class as `yolo11n`, higher precision on
  COCO and fewer dog false alarms; 0.25 is within 0.01 F1 of the best threshold on both
  sets. `yolo26s` is about 2 points better but twice as slow on CPU; switch with
  `--model yolo26s.pt` if the GPU makes speed irrelevant.
* **The Open Images "hard negative" rate is pessimistic.** I looked at the false alarms:
  most are big cats (leopards, jaguars, a tiger, servals), dogs, foxes and rabbits, and
  a few images that do contain a house cat (label noise). Dogs are the relevant
  confusion at home; wild cats are not.
* **Missed cats** are mostly partial views, unusual poses and cats that are small in the
  frame. Recall by object size has not been broken down yet.

### What is not measured yet

* Our camera, our lighting, our cat: record a few minutes from the wrist camera (or the
  webcam) and label frames; the same `eval-detect` command works on any manifest.
* GPU latency on the RTX 5060, and end-to-end latency including camera capture (the
  `detect` command prints both FPS and detector latency for a live camera).
* Video: no public cat video with box labels was reachable from the cloud container,
  so the evaluation is on still images. `rcfc detect --video` works on any video file.

## Commands

```powershell
uv sync --extra detect                       # Ultralytics + PyTorch + OpenCV
uv run rcfc detect                           # webcam 0, live window (q / Esc quits)
uv run rcfc detect --webcam 1 --track        # another camera, with ByteTrack ids
uv run rcfc detect --video cat.mp4 --save runs/cat_boxes.mp4
uv run rcfc detect --image photos/ --no-show # print boxes for each image
uv run python tools/build_detection_eval_sets.py   # ~1.4 GB of downloads, once
uv run rcfc eval-detect data/eval/coco-val2017-cat/manifest.json --device cuda:0 --out runs/eval/coco-gpu.json
```

GPU on Windows: see DEVELOPMENT.md (the locked PyTorch from PyPI is CPU-only there).
