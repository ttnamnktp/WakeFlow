# WakeFlow — Real-Time Exercise Monitoring

WakeFlow is a modular computer vision system for video-based exercise recognition, repetition counting, and reference-based movement evaluation. It was developed as an Image Analysis and Computer Vision course project. Given a webcam stream or a recorded video, the system recognizes **Squat**, **Push-up**, and **Idle**, segments exercise repetitions from body motion, and evaluates completed repetitions against reference movements. An OpenCV dashboard displays the recognized action, pose landmarks, similarity score, and separate accepted repetition counts for squats and push-ups.

## How it works

The application uses a single, configuration-driven video processing pipeline:

```text
Webcam / Video file
        |
        v
Stage 1 — Video acquisition
        |
        v
Stage 2 — Feature extraction
        |-- Action recognition: YOLO segmentation + Fixed ROI + Online TSM
        |-- Pose estimation: MediaPipe Pose Landmarker
        |
        v
Stage 3 — Temporal reasoning
        |-- Exercise routing from stable action predictions
        |-- Pose-based repetition segmentation
        |-- Reference-based DTW evaluation
        |
        v
Stage 4 — Dashboard and logging
```

- **Action recognition:** the E5/S2 classifier uses a MobileNetV2 backbone with causal Online Temporal Shift Modules (TSM), initialized from Kinetics-400 offline TSM feature weights, and an exercise classification head. Frames are sampled at a target rate of 8 FPS, with a 16-frame temporal window. YOLO person segmentation and a fixed region of interest within each window reduce background interference before classification. The current live configuration reuses segmentation bounding boxes and maintains a persistent TSM cache to reduce repeated computation.
- **Pose estimation:** MediaPipe provides body landmarks in image and world coordinates. Three normalized, smoothed 3D angular features describe each exercise: knee angle, hip angle and torso tilt for squats; elbow angle, shoulder angle and body alignment for push-ups.
- **Repetition counting:** an exercise router selects the appropriate counter after sufficiently confident and stable action predictions. A pose-based temporal counter detects a departure from the starting posture and a return after the movement, rather than counting individual classifier predictions. Interrupted attempts are not counted as completed repetitions.
- **Movement evaluation:** completed repetitions are resampled to 32 points and compared with a reference repetition using Dynamic Time Warping (DTW). The distance is converted to a similarity score between 0 and 100. By default, a completed repetition is accepted when its score is at least 75%.

Feature and reasoning modules communicate through timestamped `SignalEvent` objects and a shared, bounded `TemporalFeatureStore`. Feature extractors, reasoning modules and output consumers can be enabled or replaced through YAML configuration without changing the main processing loop.

## Installation

Run all commands from the project root (the directory containing `main.py`). A Python 3.11 virtual environment is suggested. Use a GUI-capable OpenCV installation for the live dashboard.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy opencv-python PyYAML torch torchvision ultralytics mediapipe
```

On Windows, activate the environment using `.venv\Scripts\activate` instead.

These are the main runtime dependencies. The existing `requirements.txt` contains additional environment-specific pins and does not list MediaPipe or Ultralytics; the command above is a minimal installation alternative. Use mutually compatible PyTorch, TorchVision and MediaPipe builds for your platform. If using the original pinned environment instead, install `mediapipe` and `ultralytics` separately.

### Model assets

The supplied project archive already includes the trained classifier, YOLO weights, pose model and reference videos needed by the current configuration. Check that the following paths are preserved:

```text
checkpoints/
├── recognition/kinetics_s2/
│   ├── best.pt                  # Trained three-class E5/S2 classifier
│   ├── yolo11n-seg.pt            # Person segmentation (current default)
│   └── yolo11s.pt                # Separate person detector (optional)
└── pose/
    └── pose_landmarker_full.task
assets/reference/
├── squat.mp4
└── pushup.mp4
```

No model training is required to run the supplied application. If distributing the source without model assets or reference videos, restore these files at their configured paths before launching. The reference videos must contain a complete, trackable repetition of the corresponding exercise. The optional classification training archive is described in the [Reproducing the classification experiments](#reproducing-the-classification-experiments) section.

### Device configuration

The supplied `config_dashboard.yaml` uses `device: auto` for the TSM classifier and `detector_device: mps` for YOLO. This is configured for Apple Silicon. On a machine without MPS support, change `detector_device` to `cpu` (or `cuda` on a compatible NVIDIA setup) under `feature_pipeline.modules`, in the `kinetics_s2` module's `params` section. The classifier's `device: auto` selects MPS, CUDA or CPU according to availability. CPU inference may be slower.

## Running the application

### Live webcam

```bash
python main.py --config config_dashboard.yaml --source 0
```

Use `--source 1` if the intended camera has index 1. Grant camera access to the terminal or IDE when requested. On macOS, camera permissions can be checked in **System Settings > Privacy & Security > Camera**.

Stand far enough from the camera for the relevant joints to remain visible. A stable camera and a clear side or oblique view are recommended for observing exercise motion. Allow the classifier to collect its initial temporal window before starting repetitions.

### Recorded video

Use the path to any suitable constant-frame-rate video:

```bash
python main.py --config config_dashboard.yaml --source /path/to/video.mp4
```

For a quick test using an included video:

```bash
python main.py --config config_dashboard.yaml --source assets/reference/squat.mp4
```

### Headless execution

Process a video without opening GUI windows, optionally limiting the number of input frames:

```bash
python main.py --config config_dashboard.yaml --source assets/reference/squat.mp4 --no-display --max-frames 120
```

Running `python main.py` without arguments uses `config.yaml`, which has separate preview windows instead of the combined dashboard. Use `config_dashboard.yaml` for the main interactive application.

## Dashboard

The live dashboard combines the camera view with pose overlays, current action and confidence, accepted squat and push-up counts, DTW evaluation and inference information.

- **SQUATS / PUSH-UPS:** display only accepted repetitions, not all completed or attempted movements.
- **RESET COUNTS:** resets both displayed session counts to zero without restarting the models or clearing underlying cumulative counters, evaluation history or logs.
- **Q:** quit the application. In headless mode, use `Ctrl+C`.

The DTW percentage is an experimental similarity measure relative to the selected reference movement, not a calibrated measure of clinical correctness or exercise safety.

## Configuration

The main settings are available in `config_dashboard.yaml` (combined dashboard) and `config.yaml` (separate previews).

| Setting | Purpose | Current dashboard value |
| --- | --- | --- |
| `video.source` | Default camera index or video path | `0` |
| `kinetics_s2.target_fps` | Action recognition sampling rate | `8` |
| `kinetics_s2.params.hop_frames` | New sampled frames between predictions | `2` |
| `kinetics_s2.params.roi_from_segmentation` | Reuse YOLO-seg boxes for the fixed window ROI | `true` |
| `kinetics_s2.params.persistent_tsm_cache` | Reuse temporal features across windows | `true` |
| `exercise_router.params.confidence_threshold` | Minimum classification confidence for routing | `0.75` |
| `exercise_router.params.stable_predictions` | Required consecutive matching predictions | `3` |
| `exercise_router.params.pass_percent` | Minimum DTW similarity for acceptance | `75.0` |
| `exercise_router.params.references` | Reference video paths and optional time ranges | Included videos |
| `exercise_dashboard.params.milestone_sound` | Optional macOS milestone sound | `true` |

Module names in the table refer to entries in `feature_pipeline.modules`, `reasoning_pipeline.modules` or `consumers`. The supplied YAML files contain duplicate `hop_frames` and `persistent_tsm_cache` keys in the Kinetics module; PyYAML uses the last occurrence. Keep only one occurrence of each when editing to avoid ambiguity.

The older two-class Jester TSM classifier, Farnebäck optical flow and darkness-counter demonstration remain available as optional modules; they are not the active recognition or repetition-counting approach in the dashboard configuration.

## Reproducing the classification experiments

The optional `classification-experiments.zip` archive contains the separate training and evaluation project used to develop the action recognition classifier. It is not required for running WakeFlow, which loads the already trained E5/S2 checkpoint.

The training project provides dataset preparation and preprocessing, backbone and spatial ablation experiments (E1–E6 and P0/P1/S1/S2), model training and offline evaluation. To reproduce the experiments, extract the archive from the WakeFlow root and follow the `README.md` inside the extracted training project for environment setup, UCF101 and HuMoLs datasets, external pretrained weights, cache generation, training and evaluation:

```bash
unzip classification-experiments.zip
cd classification-experiments-integration
```

These commands assume the supplied archive is named `classification-experiments.zip` and extracts to `classification-experiments-integration/`. Adjust the names if necessary. The training project uses its own working directory, configuration and dependencies. Raw training datasets must be obtained separately; if pretrained weights or caches are omitted from the archive, follow the training README to download or regenerate them.

The deployed model uses the **E5/S2** configuration (Kinetics-400 pretrained Online TSM with person segmentation and fixed ROI), with training seed 20. The training README documents the corresponding training command. If following that command, the newly trained checkpoint is saved at `runs/e5_s2_seed20/best.pt` within the training project.

To deploy a newly trained checkpoint, back up the existing WakeFlow checkpoint first, then run the following from the extracted training project directory (assuming it is directly inside the WakeFlow root):

```bash
cp ../checkpoints/recognition/kinetics_s2/best.pt \
   ../checkpoints/recognition/kinetics_s2/best.pt.bak
cp runs/e5_s2_seed20/best.pt \
   ../checkpoints/recognition/kinetics_s2/best.pt
cd ..
python main.py --config config_dashboard.yaml --source 0
```

The training archive is for action recognition experiments only; it is not needed for pose estimation, repetition counting or DTW evaluation. Offline classification scores should not be interpreted as the accuracy of the complete live system, since its runtime preprocessing and inference optimizations differ from the offline evaluation pipeline. Retraining does not guarantee numerically identical weights or scores across environments.

## Repository structure

```text
WakeFlow/
├── main.py                         # Application entry point
├── config.yaml                     # Separate preview configuration
├── config_dashboard.yaml           # Main dashboard configuration
├── requirements.txt
├── core/                           # Video source, event store, registries, pipelines
├── app/
│   ├── pipeline_runner.py          # Single runtime loop
│   └── consumers/                  # Dashboard, previews and CSV consumers
├── modules/
│   ├── recognition/                # Action recognition and model implementations
│   ├── pose/                       # MediaPipe adapter and angular features
│   ├── tracking/                   # Optional optical flow
│   └── image_stats/                # Example feature extraction
├── reasoning/
│   ├── pose_exercise/              # Router, rep counter, reference extraction, DTW
│   └── darkness_counter/           # Architecture demonstration
├── checkpoints/                    # Runtime model weights
├── classification-experiments.zip # Optional classifier training and ablation project
├── assets/reference/               # Exercise reference videos
├── experiments/                    # Runtime logs
├── tests/                          # Unit and integration tests
├── evaluate_mmfit.py               # Pose-based counting evaluation
├── evaluate_mmfit_debug.py         # Detailed counting diagnostics
└── evaluate_mmfit_classification.py # Legacy TSM classification evaluation
```

## Evaluation and logs

Each application run writes to `experiments/run_.../`. With the current configuration, `signal_events.csv` records the event index (topic, frame ID, timestamp and payload type), and `run_metadata.json` records runtime information. The event index does not serialize full prediction or evaluation payloads. Additional CSV outputs depend on the enabled consumers.

The supplied MM-Fit counting evaluation script uses externally supplied videos and annotation CSVs. It evaluates the pose counter on annotated squat and push-up sets, rather than the full recognition-to-counting pipeline:

```bash
python evaluate_mmfit.py --video /path/to/video.mp4 --labels /path/to/labels.csv --config config_dashboard.yaml --output mmfit_evaluation.csv
```

Annotations contain start frame, end frame, repetition count and exercise label (`squats` or `pushups`), without a header. Use `--frame-base 1` for one-based frame annotations. `evaluate_mmfit_debug.py` supports additional diagnostics; run it with `--help` for details. The classification evaluation script explicitly selects the legacy TSM module and should not be used to report E5/S2 classification performance without adaptation. MM-Fit data are not included in the supplied archive.

Run the test suite with:

```bash
python -m unittest discover -s tests -v
```

To profile the recognition adapter (macOS/Linux shell):

```bash
WAKEFLOW_PROFILE_S2=1 python main.py --config config_dashboard.yaml --source assets/reference/squat.mp4 --no-display
```

## Limitations

The application currently supports squat and push-up counting for a single monitored person. Performance depends on pose visibility, camera viewpoint, classifier predictions, reference selection and available hardware. The synchronous runtime does not guarantee a particular frame rate. The live shared-ROI and persistent-cache optimizations differ from the original training-time preprocessing and window-based inference; their effect on accuracy should be evaluated separately. The project is a course prototype and is not intended as a medical or professional exercise assessment tool.
