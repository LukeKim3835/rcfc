# Perception

Milestone 3A: find the cat in a camera image. Milestone 3B: keep one cat as the target
and turn the wrist camera towards it (visual servoing), tested in simulation with
injected latency.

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

## Tracking and visual servoing (3B)

Everything in this section is **simulation**. The real-arm part waits for the hardware
(Milestone 5/6).

| Module | What it does |
| --- | --- |
| `perception.targeting` | `TargetSelector`: one target from each frame's detections (same ByteTrack id; otherwise nearest inside a gate around the expected position; a new target needs 3 consistent frames). `ConstantVelocityFilter`: alpha-beta filter with capture-time stamps |
| `perception.servo` | Camera model (`CameraIntrinsics`, fovy 60 degrees like the MJCF), `interaction_matrix`, `camera_jacobian`, `project` / `back_project`, `VisualServoController` (IBVS + safety limits) |
| `sim.servo_sim` | Cat path generator, simulated detector, kinematic and MuJoCo servo models, `run_episode` with metrics |

ByteTrack itself comes with Ultralytics: `rcfc detect --track` shows the ids on a live
camera or video. Without labelled cat video its id switches are not measured yet.

### Visual servoing in one page

The goal is to keep the cat at the image centre. Let `s = (x, y)` be the cat's centre
in normalised image coordinates (pixels minus principal point, divided by the focal
length). For a point that does not move, the image motion caused by the camera's own
motion is

    s_dot = L(x, y, Z) . v_cam          L: 2 x 6 "interaction matrix", Z: depth

where `v_cam = (v, w)` is the camera's linear and angular velocity in its own frame. The
camera is carried by the arm, so `v_cam = J_cam(q) . q_dot`, with `J_cam` built from the
joint axes exactly like the TCP Jacobian in KINEMATICS.md (column i: `w_i x (p_cam - o_i)`
and `w_i`, rotated into the camera frame). Together `s_dot = J_s . q_dot` with the 2 x 3
image Jacobian `J_s = L . J_cam` (checked against finite differences in
`tests/test_visual_servo.py`). Asking the error `e = s - s*` to decay as `e_dot = -gain . e`
gives the IBVS law

    q_dot = -gain . J_s^+ . e  +  (I - J_s^+ J_s) . k (q_nominal - q)

Two image coordinates do not use all three joints; the second term spends the remaining
freedom (roughly "move along the line of sight") on staying near the ready posture.
`Z` comes from intersecting the viewing ray with the floor (the cat walks on it), so no
extra sensor is needed.

Safety (`VisualServoController.command`): joint rates are scaled down together to the
mode's velocity limit (0.5 x vendor maximum in supervised mode), targets are clipped to
the joint range minus 0.05 rad, and a target that the collision checker rejects is not
sent (the arm holds). The loop streams joint targets at 50 Hz; the current `RobotArm`
interface only has whole motions (`move_joints`), so **how streaming targets go through
`SafetyGuard` is an open design decision** for Milestone 5 (proposal: a
`stream_joint_target` command validated per step with the same limit, velocity and
collision checks, plus a watchdog that stops the arm if targets stop arriving).

### Latency, and three ways to deal with it

A detection describes the past: the image was captured `latency` seconds ago, and the
camera and the cat have both moved since. Three ways of using it:

* **none**: use the pixel position as if it were current.
* **ego**: convert it to a floor point with the camera pose *at capture time* (the loop
  keeps a history of joint positions), then project that point with the *current*
  pose. This removes the error caused by our own motion.
* **predict**: ego, plus a constant-velocity filter on the floor point, predicted forward
  to now. This also accounts for the cat's motion.

Why latency hurts: the loop is an integrator with a delay. For gain `k` and total delay
`T` it stays stable only while roughly `k . T < pi / 2`. With `k = 6/s` that is
`T < 0.26 s`, and `T` is the detection latency plus half a camera frame plus the servo lag
(about 0.06 s in the model), so trouble starts at about 0.2 s of detection latency.

### Experiment

`tools/servo_latency_experiment.py`: 60 s episodes, 10 seeded cat paths per setting (cat:
45 x 20 x 25 cm box walking 0.3, trotting 0.7 or dashing 1.5 m/s between random points
0.7 to 1.4 m in front of the robot, pausing in between). Simulated detector (assumed, not
measured): 30 fps, found with probability 0.9 when at least 40 % of the box is in the
image, 3 % box-edge noise, 1 % false positives per frame, latency as set +-10 ms.
Supervised-mode speed limit. Kinematic servo model (first-order lag 0.06 s, vendor speed
limit); a subset re-run with the MuJoCo servo model. When the target is lost for 0.7 s
the arm holds still (searching is Milestone 6). Raw rows:
[results/3b](results/3b).

![Visual servoing vs latency](images/servo_latency.png)

Fraction of time the cat is within 64 px of the image centre (10 episodes each):

| Gain | Compensation | 0 s | 0.1 s | 0.2 s | 0.3 s | 0.5 s |
| --- | --- | --- | --- | --- | --- | --- |
| 2.5/s | none | 0.74 | 0.74 | 0.71 | 0.62 | 0.27 |
| 2.5/s | ego | 0.74 | 0.62 | 0.53 | 0.47 | 0.38 |
| 2.5/s | predict | 0.75 | 0.78 | 0.75 | 0.72 | 0.63 |
| 6/s | none | 0.67 | 0.70 | 0.25 | 0.03 | 0.02 |
| 6/s | ego | 0.90 | 0.82 | 0.73 | 0.62 | 0.48 |
| 6/s | predict | **0.93** | **0.90** | **0.84** | **0.79** | **0.67** |

MuJoCo servo model, gain 6/s, 3 episodes each: none 0.88 (0 s) and 0.46 (0.2 s);
predict 0.93 (0 s) and 0.86 (0.2 s). Same picture as the kinematic model.

![One episode with and without compensation](images/servo_timeseries.png)

What it shows (in simulation, with an assumed detector):

* **Without compensation a fast loop oscillates.** At gain 6/s and 0.2 s latency the
  image error swings by +-150 px at about 1 Hz until the cat escapes (time series above);
  the joints travel about 2.6 times as far as with prediction. Lowering the gain to 2.5/s keeps it stable up to
  about 0.3 s, but the cat is centred less often.
* **Ego-motion compensation alone removes the oscillation** (flat joint travel) but lags
  a moving cat, so it loses to "none" at low gain.
* **Prediction wins everywhere**: it allows the high gain and degrades gracefully, still
  0.79 centred at 0.3 s. It costs more joint motion (the camera anticipates the cat).
* Defaults: `predict`, gain 6/s. Re-check once the real camera latency is measured
  (`rcfc detect` prints it; target well below 0.2 s).

Not modelled: the camera's own motion blur and rolling shutter, a cat climbing or
jumping (it stays on the floor plane), occlusions, the gripper in view, a camera that is
not exactly where the model says. The tracker's real id switches are not measured.

### Watching it

`rcfc servo-sim --view` opens one window with a row per run: on the left the scene from
behind the robot (arm, a cat stand-in walking on the floor, a red disc where the
controller believes the cat is), on the right the wrist camera with the newest accepted
detection (green box, drawn where it was seen, so it trails by the latency), the point
the controller steers on (yellow cross), the true cat centre (red dot) and the 64 px
centre zone. `--compare none` adds a second row with the same cat and the same noise
but another compensation. Space pauses, q quits; `--save` writes an mp4. The stand-in
and the disc exist only in the viewer's copy of the model.

![servo-sim --view, latency 0.2 s](images/servo_view.png)

### Commands

```powershell
uv run rcfc servo-sim --view --latency 0.2 --compare none   # watch: prediction vs none
uv run rcfc servo-sim                                   # 60 s, latency 0.1 s, predict, gain 6
uv run rcfc servo-sim --latency 0.3 --compensation none # watch it fall apart
uv run rcfc servo-sim --plant mujoco --seed 3           # MuJoCo servo model (sim extra)
uv run --extra sim --with matplotlib python tools/servo_latency_experiment.py
```
