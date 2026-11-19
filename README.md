# WakeFlow

**A modular, real-time video pipeline for exercise recognition and motion analysis.**

WakeFlow processes a camera feed or video file through one configurable pipeline. Feature extractors produce timestamped signals, reasoning modules interpret those signals, and consumers display or log the results. Modules are registered in `config.yaml` rather than hardcoded in the runtime loop.

> **Project status:** Action recognition and motion-feature extraction are implemented. The pixel-mean/darkness-counter pair is a working **architecture demo**, not an exercise repetition counter. General squat/push-up rep counting and movement-quality assessment are future work.

## Features

- **Online TSM:** frame-stream action recognition for **Squat** and **Push-up** using a trained checkpoint; configurable sampling rate and logit smoothing.
- **Optical flow:** Farnebäck motion estimation, tracked points, and time-series signals such as displacement energy `E(t)` and flow magnitude.
- **Pixel mean (demo):** average BGR channel value per frame, published as `image.pixel_mean`.
- **Darkness counter (demo):** counts a dark episode once after the pixel mean remains below a configurable threshold for at least three seconds; publishes `decision.darkness`.
- **Consumers:** live OpenCV previews, configurable text overlays, CSV logging, and event indexing.
- **Extensible modules:** independently configured feature extractors, reasoning modules, and consumers.

## Architecture

**One entrypoint, one video loop:** `main.py` calls `app/pipeline_runner.py`. The runner has no branch for a specific feature extractor or reasoning algorithm.

```text
main.py
  └── app/pipeline_runner.py                    # One runtime loop
       ├── VideoSource                          # Layer 1: video → FramePacket
       ├── FeaturePipeline                      # Layer 2: feature modules
       │    ├── TSMAdapter                      # action.tsm
       │    ├── OpticalFlowAdapter              # flow.observation, motion.summary
       │    └── PixelMeanModule                 # image.pixel_mean (demo)
       ├── ReasoningPipeline                    # Layer 3: reasoning modules
       │    └── DarknessCounter                 # decision.darkness (demo)
       └── configured consumers                 # Layer 4: preview / logs
            ├── MainPreviewConsumer
            ├── FlowPreviewConsumer
            └── CSV / event-index consumers

Shared infrastructure: SignalEvent → TemporalFeatureStore
```

Each module returns `SignalEvent(topic, frame_id, timestamp_s, payload)`. The **payload remains module-specific**. The shared `TemporalFeatureStore` retains bounded per-topic histories, including feature and reasoning events:

- `feature_events`: *new* Stage-2 events emitted for the current frame.
- `store.latest(topic, ...)`: latest retained event for a topic.
- `store.window(topic, start_s, end_s)`: retained history within a time window.

Stage 3 can use current `feature_events`, historical data from the store, or both. Different feature modules may run at different rates; the store **does not** interpolate or automatically align their samples. Consumers receive the current frame, new events, and the shared store through `FrameContext`.

## Installation

1. Use a Python environment compatible with the project's dependencies. From the repository root, install the current requirements:

   ```bash
   python -m pip install -r requirements.txt
   ```

   `requirements.txt` was initially generated using `pip freeze`; it may contain packages beyond the minimal runtime requirements. The main libraries include NumPy, OpenCV, PyYAML, and PyTorch for TSM.

2. Supply the **Online TSM backbone code** and a compatible **trained checkpoint**. One suggested layout is:

   ```text
   modules/recognition/backbones/mobilenet_v2_tsm.py
   checkpoints/recognition/online_tsm/mobilenet_v2/best.pt
   ```

   If the backbone imports additional files from the original TSM repository, those dependencies must also be available. Checkpoints are model assets, not Python modules; avoid committing large weights to Git unintentionally.

3. Set the corresponding paths in `config.yaml` under `recognition` (examples shown; use paths that actually exist):

   ```yaml
   recognition:
     tsm_dir: modules/recognition/backbones
     checkpoint: checkpoints/recognition/online_tsm/mobilenet_v2/best.pt
     # Keep the existing classes, device, warmup, and smoothing settings.
   ```

   Alternatively, keep an external backbone/checkpoint and pass `--tsm-dir` and `--checkpoint` when launching.

## Quick start

Run from the **WakeFlow repository root**:

```bash
python main.py
```

Other supported options:

```bash
# Run on a video without GUI, stopping after 120 input frames
python main.py --source /path/to/video.mp4 --no-display --max-frames 120

# Override model locations for one run
python main.py --tsm-dir /path/to/online_demo --checkpoint /path/to/model.pt

# Run the optional synthetic-pose demonstration configuration
python main.py --config config_pose_demo.yaml
```

`--mode` is no longer used: enable or disable individual feature modules, reasoning modules, and consumers in `config.yaml`.

**GUI controls:** `Q` quits; `R` requests a tracking-reference reset in modules that support it. A tracking reset is **not** interpreted as an exercise repetition. The controls are unavailable with `--no-display`.

## Project layout

```text
WakeFlow/
├── main.py                     # CLI entrypoint
├── config.yaml                 # Runtime configuration and plugin registration
├── core/                       # Contracts, registries, pipelines, scheduling, store
├── modules/                    # Layer 2: feature extraction algorithms/adapters
│   ├── recognition/            # Online TSM
│   ├── tracking/               # Farnebäck flow and derived motion signals
│   └── image_stats/            # Pixel mean example
├── reasoning/                  # Layer 3: reasoning algorithms (e.g. darkness counter)
├── app/
│   ├── pipeline_runner.py      # Single runtime loop
│   └── consumers/              # Layer 4: previews and log writers
├── checkpoints/                # Local model weights, if stored in the repo layout
├── experiments/                # Output from recorded runs
├── tests/                      # Unit and integration tests
├── training/                   # Model training scripts
└── docs/
    └── ADDING_MODULES.md       # Step-by-step module development guide
```

The Stage-3 contracts, registry, and dispatcher live in `core/reasoning_interface.py`, `core/reasoning_registry.py`, and `core/reasoning_pipeline.py`. Feature and reasoning **algorithms** belong in `modules/` and `reasoning/`, respectively.

## Configuration and extensions

- `feature_pipeline.modules`: register Stage-2 classes and set `enabled`, `target_fps`, and constructor parameters.
- `reasoning_pipeline.modules`: register Stage-3 classes; use `params` for input/output topics, thresholds, and other constructor arguments.
- `consumers`: register CSV writers, previews, and other output handlers.
- `main_preview.params.extra_fields`: display simple scalar/text payload attributes without adding a new renderer.

Adding a new algorithm should **not** require editing `main.py`, `app/pipeline_runner.py`, or the shared pipeline classes. A custom chart or skeleton renderer typically requires a new consumer, registered through configuration.

For a worked example covering `PixelMeanModule` → `DarknessCounter` → overlays and an optional live chart, see **[Adding Modules](docs/ADDING_MODULES.md)**.

## Logs and tests

Every run creates a directory under `experiments/run_.../`. Depending on the enabled consumers and modules, its contents can include:

- `signal_events.csv`: event index (`topic`, `frame_id`, `timestamp_s`, `payload_type`) — **not** full payload serialization.
- `tsm_inference.csv`: TSM inference outputs.
- `motion_summary.csv`, `motion_tracks.csv`: motion and tracked-point data.
- `flow_fields/*.npy`: sampled dense flow fields, if configured.
- `run_metadata.json`: run configuration summary and observed topics.

Run the test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests cover core contracts and representative integration paths. Webcam behavior and the actual TSM checkpoint should also be checked on the target machine.

## Current limitations

- `DarknessCounter` validates the Stage-2 → Stage-3 → Stage-4 integration; it does **not** count squat or push-up repetitions.
- The runtime is synchronous. Asynchronous producers would require additional handling for event ingestion and timestamps.
- The in-memory feature store is bounded; its history length depends on configured limits and per-topic sample rates.
- The current TSM loading path targets the existing MobileNetV2-TSM implementation. Adding different backbone architectures requires a compatible loader and temporal-cache handling, not just an additional checkpoint file.
