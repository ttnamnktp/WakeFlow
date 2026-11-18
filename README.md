# Exercise Monitor — Single Feature Pipeline

## Architecture

**One runtime entrypoint, one video loop.** Run `python main.py` from this directory.

```
main.py
  -> app/pipeline_runner.py          # one frame loop, no model-specific branches
      -> VideoSource                # Layer 1: FramePacket
      -> FeaturePipeline            # Layer 2: configured feature modules
          -> SignalEvent(topic, frame_id, timestamp_s, payload)
          -> TemporalFeatureStore    # timestamp-keyed bounded histories
      -> configured consumers        # Layer 4: CSV, preview, future consumers

Layer 3: Counting / temporal segmentation are not yet implemented.
```

The TSM and Farnebäck implementation files are unchanged from the previous
Feature Stream package. This refactor changes **integration only**: it does
not change model weights, logit smoothing, flow calculations, resolutions,
tracker resets, or per-module frame sampling rates.

## Run

Use the working Python environment containing `numpy`, `opencv-python`,
`PyYAML`, and (when TSM is enabled) `torch`.

```bash
python main.py \
  --tsm-dir "/Users/Nam/Desktop/M2_2026_2027/Image analysis and Computer vision/project/temporal-shift-module/online_demo" \
  --checkpoint "/Users/Nam/Desktop/M2_2026_2027/Image analysis and Computer vision/project/temporal-shift-module/online_demo/online_tsm_exercise_best.pt"
```

`--mode` no longer exists. In `config.yaml`, set `enabled: true/false` under
`feature_pipeline.modules` to run any subset of modules. Examples:

```bash
python main.py --source /path/to/video.mp4 --no-display --max-frames 120
python main.py --config config_pose_demo.yaml  # flow + synthetic pose
python -m unittest discover -s tests -v
```

GUI controls: Q = quit; R = ask tracking modules to reset their reference
without interpreting that change as a rep. No keys in `--no-display` mode.

## What goes where?

- `core/signal_event.py`: common output wrapper. `payload` stays module-specific.
- `core/module_interface.py`: feature modules implement `process(FramePacket)`.
- `core/module_registry.py`: reads `feature_pipeline.modules`; supports
  dynamic `package.module:Class` paths from trusted local config.
- `core/pipeline.py`: scheduler, validation, feature dispatch, store ingestion.
- `core/feature_store.py`: bounded per-topic history, `latest()` and `window()`.
- `modules/recognition/tsm_adapter.py`: wraps unchanged TSM model.
- `modules/tracking/optical_flow_adapter.py`: wraps unchanged tracker + signals.
- `app/consumers/registry.py`: independently loads consumers from `consumers:`.
- `app/consumers/*.py`: specific loggers and OpenCV views subscribed to topics.
- `app/pipeline_runner.py`: **only** loops over frames, events, consumers,
  and handles basic Q/R GUI controls.

## Adding a Stage-2 module (e.g. MediaPipe)

1. Add `modules/pose/mediapipe_adapter.py` exposing `process(frame)` returning
   zero or more `SignalEvent(topic='pose.landmarks', ...)` with correct frame/time.
2. Add a config entry under `feature_pipeline.modules` with the class import
   path and `target_fps`. Model assets/dependencies must be available locally.
3. The new topic is automatically indexed in `signal_events.csv` and accessible
   in `TemporalFeatureStore`. **This does not automatically render, log payload
   values, count reps, or understand landmark semantics.**

## Adding a Stage-4 consumer (e.g. PoseVisualizer)

1. Define a class with `__init__(*, run_dir, ...)`, `process(FrameContext)`,
   and optionally `close()` / `metadata()`.
2. Add it under `consumers:` in config with `class`, optional `params`,
   `params_from`, `display_only`, and `requires_modules`.
3. Do **not** touch `main.py` or `app/pipeline_runner.py`.

Example: `examples/topic_counter.py` is an additional consumer that counts
all emitted topics. It can be enabled with this config snippet:

```yaml
  - name: topic_counter
    class: examples.topic_counter:TopicCountConsumer
    enabled: true
```

The source `FramePacket.bgr` is always unflipped. Preview mirror settings
change display only. Consumers receive a `FrameContext` holding the current
frame, this frame's events, feature store, and module call counters. There is
no asynchronous queue or timestamp interpolation in this version.

## Files and tests

- `experiments/run_.../signal_events.csv`: index for every topic, **not** full
  payload serialization.
- `tsm_inference.csv`, `motion_summary.csv`, `motion_tracks.csv`, and
  `flow_fields/*.npy` retain their previous formats.
- The tests use a fake TSM recognizer for integration; a real checkpoint and
  webcam still need to be tested on your macOS environment before merge.
