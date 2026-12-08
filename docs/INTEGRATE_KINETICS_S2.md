# WakeFlow — Kinetics E5/S2 classification integration

**Status:** Source + adapter + fake-model tests included. **NOT RUNNABLE WITH
ACTUAL KINETICS CLASSIFICATION until the user supplies a fully trained E5/S2
3-class checkpoint**. The official 2019 Kinetics-400 pretrained checkpoint is
not a Squat/Push-up/Idle trained head.

This patch is meant to be copied into the existing WakeFlow repository on
`nam/integrate-classifier`. It adds only a stage-2 module, its test and docs.
It does NOT modify `main.py`, `core/`, `app/pipeline_runner.py` or existing modules.

## Files

- `modules/recognition/kinetics_s2/adapter.py`: Stage-2 module, emits
  `SignalEvent(topic='action.kinetics_s2', ...)` after 16 sampled frames and
  every four subsequent sampled frames.
- `modules/recognition/kinetics_s2/{models,roi,segmentation,...}`: *source-copied*
  from the user's `classification-experiments-integration.zip`, preserving
  model definition, strict checkpoint loader and preprocessing geometry.
- `tests/test_kinetics_s2_adapter.py`: fully mocked ROI+model pipeline test.
- `config_kinetics_s2.snippet.yaml`: entry to **append** under
  `feature_pipeline.modules` (NOT a standalone project config).

## Apply on Mac

From the `WakeFlow` root on `nam/integrate-classifier`:

```bash
# Unzip patch into existing WakeFlow root, not a parent directory:
unzip -o /path/to/WakeFlow_Kinetics_S2_patch.zip -d .

# Extract pretrained YOLO model files from the original experiment archive:
mkdir -p checkpoints/recognition/kinetics_s2
python - <<'PYCODE'
from zipfile import ZipFile
from pathlib import Path
z=ZipFile('/absolute/path/classification-experiments-integration.zip')
root='classification-experiments-integration/pretrained/'
output=Path('checkpoints/recognition/kinetics_s2')
for filename in ('yolo11s.pt','yolo11s-seg.pt'):
    (output/filename).write_bytes(z.read(root+filename))
    print('Copied', output/filename)
PYCODE
```

**A trained checkpoint is still required.** In your experimental project,
train E5/S2 (see `KINETICS_SPATIAL_EVAL.md`), then copy the chosen checkpoint:

```
classification-experiments-integration/runs/<kinetics_e5_spatial_suite>/e5_s2_seedXX/best.pt
    -> WakeFlow/checkpoints/recognition/kinetics_s2/best.pt
```

Do **not** substitute the official Kinetics-400 .pth or one of the packaged
Jester/ImageNet 3-class checkpoints. The adapter checks metadata and fails
loudly rather than silently evaluating the wrong model.

In `config.yaml`, append the contents of `config_kinetics_s2.snippet.yaml`
(as a single item nested under `feature_pipeline.modules`). For an initial
replacement test, set the old `tsm` module's `enabled: false` to avoid loading
its checkpoint or running it alongside Kinetics S2. `optical_flow` remains
independent and receives the original BGR frames. No runner modifications.

**Display:** Existing generic `MainPreviewConsumer.params.extra_fields` can
show `topic: action.kinetics_s2`, `field: predicted_class`, `label: Action`,
`max_age_s: 2.0`; also `confidence` and `segmentation_fallback_frames`.
The legacy TSM-specific CSV consumer expects `action.tsm` with legacy payload;
leave it disabled or unchanged; it will not automatically record new payload
values. `signal_events.csv` records the new topic's metadata automatically.

Install YOLO if needed (`python -m pip install ultralytics`); torch, torchvision,
OpenCV, numpy, PyYAML should already be available in `online-tsm`. To validate:

```bash
python -m unittest discover -s tests -p test_kinetics_s2_adapter.py -v
python -m unittest discover -s tests -v
python main.py --source path/to/video.mp4
```

## Exact preprocessing & inference semantics

1. WakeFlow's per-module scheduler sends ~8 frames/s to this adapter.
2. A 16-frame causal buffer accumulates about 2 seconds of video. No output
   during warmup, then one action event every 4 scheduled frames (~0.5 s).
3. For each completed window, YOLO11s detection selects plausible person boxes,
   retains an approximate target across frames, computes the union and adds 15%
   margin. **ROI is fixed within that 16-frame window**, never dynamic frame ROI.
4. YOLO11s-seg independently chooses the largest person mask per frame.
   The mask is projected into that fixed ROI; pixels outside become RGB 114.
   A missing/out-of-ROI mask falls back to the unmasked P1 fixed crop.
5. RGB 224x224 is ImageNet normalized; `forward_clip` restarts temporal cache,
   executes the causal Online TSM on all 16 samples, and averages all 16 logits.
   Softmax yields Squat / Push-up / Idle scores.
6. Event timestamp/frame_id equals the final frame of the observed window.

## Limitations you MUST report

- S2's original fixed ROI used an entire preselected offline 16-frame window.
  This is a **delayed windowed inference adaptation**, not the original
  per-frame webcam demo; a new fixed ROI is recomputed for each completed
  sliding window, still never from future frames after the emitted event.
- The 8 FPS scheduler produces 16 observations over ~1.875s (when perfectly
  regular), whereas cached training windows cover ~2s. Real webcam sampling,
  latency, accuracy and frame drops require measurement; they are not claimed.
- 2 YOLO passes + 16 online model forward steps every 4 scheduled frames
  can be slow on an MPS Mac. Benchmarks are required; no FPS promised.
- Selecting the largest person mask can mismatch the detected ROI target in
  multi-person scenes. Not a reliable target identity tracker.
- There is no separate per-frame output during warmup or between hops.
  Downstream reasoners and consumers must subscribe to `action.kinetics_s2`
  and tolerate sparse asynchronous topics; they do not automatically accept
  this payload in place of `action.tsm`.
- `source_frame` is never modified, so optical flow and other modules are
  unaffected.
- For a reproducible metric, reevaluate on held-out videos using the exact
  new streaming window path; the historical 0.905 Macro-F1 score belongs to
  Jester E1/S2 *offline*, not to this Kinetics E5/S2 system.

## Scope and Git safety

This bundle intentionally does not include original experimental caches,
YOLO weights, Kinetics pretrained .pth or trained E5/S2 weights. Copy the two
YOLO weights from the uploaded archive and the E5/S2 trained best.pt from the
completed local experiments. Do not use blanket `git add .` while the `data/`
folder remains untracked. Exclude `.pt`, `.pth` and raw videos from Git unless
using Git LFS intentionally.
