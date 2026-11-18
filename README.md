# Exercise Monitor — Stage 3: Optical Flow integrated with Core and TSM

**Stage 3 extends the working Stage 2; it does NOT modify**
`core/{data_types,video_source,frame_manager}.py`,
`modules/recognition/{online_tsm,preprocessing}.py`, or the TSM checkpoint.

**Status:** Module 1 Online TSM and Module 2 Farnebäck are implemented,
independently testable, and capable of running on the **same FramePacket stream**.
There is **no rep detector, action temporal fusion, pose/person segmentation, or quality scoring** yet.

## 1. Install

Keep your working Python 3.10 `online-tsm` conda environment; use your existing
`numpy`, `opencv-python`, `PyYAML`, and `torch` packages. No training data is required.

If you already have Stage 2: extract the **Stage 3 patch ZIP inside your existing
`exercise-monitor/` directory**, preserving directory structure and overwriting
`main.py`, `config.yaml`, and `README.md`. Your original TSM source/checkpoint
remain at their current locations; do not move or retrain them.

For new machines, use the complete Stage 3 ZIP instead.

## 2. Verify

From the `exercise-monitor/` directory:

```bash
python -m unittest discover -s tests -v
```

Expected: 12 passing offline tests. These cover inherited Stage 2 behavior,
known 2D synthetic translation, flow E(t), auto reinitialization, missing
features, CSV/field files, and two-module timestamp synchronization (the
last test uses a **fake** TSM recognizer, not your real checkpoint).

## 3. Run step by step

**A. Module 2 alone, no torch/checkpoint required:**

```bash
python main.py --mode flow
```

Two OpenCV windows appear: the original camera preview, and the optical-flow
arrows/trajectories/E(t)/speed dashboard. At startup, the tracker automatically
chooses Shi–Tomasi corners from the **whole** resized frame; no ROI selection.

**B. Both modules in the same process / on the same frames:**

```bash
python main.py --mode both \
  --tsm-dir "/Users/Nam/Desktop/M2_2026_2027/Image analysis and Computer vision/project/temporal-shift-module/online_demo" \
  --checkpoint "/Users/Nam/Desktop/M2_2026_2027/Image analysis and Computer vision/project/temporal-shift-module/online_demo/online_tsm_exercise_best.pt"
```

**C. Stage 2 regression mode unchanged:**

```bash
python main.py --mode tsm --tsm-dir "YOUR_OLD_ONLINE_DEMO" \
  --checkpoint "YOUR_WORKING_CHECKPOINT_PT"
```

Other modes: `--mode core` checks only the core webcam loop.
Default mode remains `tsm` to avoid changing existing Stage 2 commands.

**D. Repeatable video-file test (no GUI):**

```bash
python main.py --mode flow --source "/absolute/path/test.mp4" --no-display
python main.py --mode flow --source "/absolute/path/test.mp4" --no-display --max-frames 120
```

The existing `VideoSource` expects constant-FPS video. Its timestamps are
`frame_id/fps` for files and monotonic times for webcam. For full TSM + flow
video replay, use `--mode both` and pass model paths. A single loop may process
frames more slowly than capture speed; this initial architecture prioritizes
traceability and has no background camera thread.

**Controls:** `Q` quit. `R` optional: manually re-anchor flow tracking on the
**next** frame, preserving continuous dense flow. No keypress is needed to
start tracking. Re-anchoring can also happen automatically on severe track
loss; both cases are recorded as distinct `status` events and increment
`reference_epoch`.

## 4. Source layout and contracts

```text
main.py                          One-source orchestrator. No CV algorithms.
config.yaml                      Model, flow, logging and visualization settings.
core/                            Stage 1 unchanged; FramePacket shared by both.
modules/recognition/             Stage 2 unchanged: OnlineTSMRecognizer -> ActionOutput.
modules/tracking/farneback.py    FramePacket -> FlowObservation (field + tracks).
modules/tracking/motion_signals.py
                                 FlowObservation -> MotionOutput (scalar signals).
experiment_logger/signal_logger.py
                                 Stage 2 unchanged: one CSV row per actual TSM call.
experiment_logger/motion_logger.py
                                 One motion summary row per processed video frame,
                                 optional per-point CSV and occasional .npy field.
visualization/dashboard.py       Displays only; never modifies FramePacket.bgr.
tests/                           Unit tests plus two-module offline smoke test.
```

Raw `FramePacket.bgr` is **unflipped**. Recognition uses its unchanged Stage 2
preprocessing. Flow uses an independent 320x240 BGR->grayscale copy.
`mirror_preview` changes display only, including the arrows in the flow
window; it never changes inference/tracking input.

- `FlowObservation`: `frame_id`, `timestamp_s`, flow field with shape
  `(240,320,2)`, corner origins, current points, valid mask, `reference_epoch`,
  `reference_frame_id`, `status`, time delta.
- `MotionOutput`: same frame ID and timestamp, plus `E_px2`, `rms_px`,
  mean tracked flow `u,v`, mean tracked magnitude, mean full-field magnitude,
  valid/initial tracked point count. Missing signals are **empty in the CSV**,
  not falsely recorded as zero.

## 5. Mathematical signal and units

Track Shi–Tomasi corners `p_j` along the **dense** Farnebäck field by
bilinear sampling at their *current previous-frame position*:

`p_j(t+1) = p_j(t) + F_t(p_j(t))`.

Within a tracking epoch, define the fixed `origin_j = p_j(t_ref)` and:

`E(t) = mean_{j valid} ||p_j(t) - origin_j||^2`  [pixels²],

`RMS(t) = sqrt(E(t))`  [pixels],

`mean_track_magnitude = mean_{j valid} ||F_t(p_j(t))||` [pixels/frame].

This E is displacement relative to the current tracking **epoch**,
**not a rep count**, and is *not guaranteed to return to zero* after a cycle.
Reasons include tracking drift, camera motion, loss of points, background
features, and different starting/ending body configurations.

When enough points are lost, an automatically initialized new epoch produces
`E=0` because the origin changes: this is a **tracking event, not a rep**.
Look at `reference_epoch`, `reference_changed`, `status`, `valid_points`.
Plots break their line at epoch boundaries to avoid implying continuity.

## 6. Parameters: inherited vs newly proposed

| Parameter | Default | Origin / effect |
|---|---:|---|
| `size_wh` | 320×240 | Prior `test_flow_E.py`, fixed size (may distort a non-4:3 source) |
| `max_points` | 100 | Prior experiment; limits tracking points |
| `quality_level`, `min_distance`, `block_size` | .01, 6, 5 | Prior Shi–Tomasi settings |
| `pyr_scale`, `levels`, `winsize`, `iterations`, `poly_n`, `poly_sigma`, `flags` | .5, 3, 15, 3, 5, 1.2, 0 | Prior Farnebäck settings |
| `min_points` | 10 | Prior experiment's minimum-features check |
| `auto_reinitialize` | true | **New**: restart only tracking epoch if tracks collapse |
| `min_valid_fraction` | .20 | **New**: how many corners must survive; affects reinit frequency |
| `grid_step`, `arrow_scale`, `arrow_threshold` | 12, 6, .25 | Prior experiment, display only |
| `field_save_every`, `field_downsample` | 10, 4 | Prior experiment, logging only |
| `log_tracks` | true | Log all point locations; **can grow large** |

No manual ROI is used, so static background can dominate detected corners.
The baseline is **exploratory**. Human-specific tracking, automatic rep reference
selection, temporal fusion, and counting remain independent future tasks.

## 7. Where to inspect results

Each run creates `experiments/run_YYYYMMDD_HHMMSS_microseconds/`:

```text
run_metadata.json        Config/provenance including TSM checkpoint SHA-256 in tsm/both.
tsm_inference.csv         Only in tsm/both; one row per actual inference, including warmup.
motion_summary.csv        Only in flow/both; one row per decoded video frame.
motion_tracks.csv         Optional; one row per tracked point per frame.
flow_fields/
  flow_00000010.npy       Optional sampled field snapshots, IDs in filenames.
```

**Alignment:** join `tsm_inference.csv` to `motion_summary.csv` on `frame_id`
(and verify `timestamp_s`). Never forward-fill logits in raw logs; a TSM row
only exists when the model ran. Each `flow_fields/*.npy` stores vectors
`(u,v)` still measured in **pixels of the original 320×240 flow image per
processed frame**. Downsampling only removes spatial grid points.

**Useful diagnostic checks:** `flow_ready`, `delta_time_s`, `status`,
`reference_epoch`, `valid_points`, `mean_field_magnitude_px_frame`,
`mean_track_magnitude_px_frame`. A blank/featureless scene can still yield a
dense flow field; its E(t) is *missing*, not zero.

The Stage 3 code computes and shows all diagnostics, but real-model numerical
parity between Stage 2 and Stage 3 still needs your actual TSM checkpoint and a
fixed video. Unit tests and fake-model integration tests do **not** establish
real-model accuracy.

---

## Experimental unified feature pipeline (opt-in)

An additive, config-driven feature-stream integration now lives in `core/` and
`app/pipeline_runner.py`. It wraps the original TSM and Farneback algorithms
without editing their implementations. The **existing default and `--mode
core/tsm/flow/both` paths are unchanged**. To use the new engine:

```bash
python main.py --mode pipeline --source /path/to/video.mp4 --no-display \
    --tsm-dir /path/to/online_demo --checkpoint /path/to/your_checkpoint.pt
```

Try the module extension without a TSM checkpoint:

```bash
python main.py --mode pipeline --config config_pose_demo.yaml \
    --source /path/to/video.mp4 --no-display
```

`config_pose_demo.yaml` uses **fake synthetic pose values**, not real MediaPipe.
The new pipeline writes `signal_events.csv` indexing *all* emitted topics; the
existing TSM/motion CSVs are still written for their original topics.

For the full interface/merge contract, examples, data-flow explanation, and
limitations, see **[`docs/FEATURE_STREAM_ARCHITECTURE.md`](docs/FEATURE_STREAM_ARCHITECTURE.md)**.
