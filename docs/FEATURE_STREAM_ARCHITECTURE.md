# Feature Stream v1 — Architecture + merge contract

**Status:** working opt-in integration (`python main.py --mode pipeline`), built on top of the unchanged original TSM/Farneback algorithms. Does **not** implement action segmentation, counting, or MediaPipe.

## Why this design

The four stages communicate via **explicit contracts**. Stage 2 produces *a time-indexed stream of typed events*, not an ever-growing fixed dictionary of all feature types. Each new module can publish previously unknown topics without changing `main.py`, the engine, or the preexisting feature modules.

```text
Layer 1:  VideoSource.read()  ->  FramePacket(frame_id, timestamp_s, bgr)
                                         |
Layer 2:  FeaturePipeline schedules registered FeatureModules
            TSMAdapter               OpticalFlowAdapter          PoseMock (optional)
            |                        |             |              |
            action.tsm         flow.observation  motion.summary  pose.mock
                                         |
            SignalEvent(topic, frame_id, timestamp_s, typed_payload)
                                         |
            TemporalFeatureStore [bounded history per topic]
                                         |
Layer 3:  [future] reader: store.window(topic, start_s, end_s)
          e.g., action segmentation, rep counting, quality evaluation
                                         |
Layer 4:  old specialized CSV loggers + generic signal_events.csv index;
          legacy preview windows (if display enabled)
```

Note: `FeaturePipeline`, `ModuleRegistry`, schedulers, and the store are **infrastructure**, not the CV inference/model or the Stage-3 reasoning itself. The store is the communication boundary between layers 2 and 3.

## Exact interface to implement when merging a module

```python
from core.data_types import FramePacket
from core.signal_event import SignalEvent

class MyFeatureModule:
    def __init__(self, model_path: str = '', **params):
        # Load model/prepare state once, NOT inside process().
        ...

    def process(self, frame: FramePacket):
        output = ...  # Your module's own dataclass or other typed payload.
        return [SignalEvent(
            topic='my_team.my_signal',
            frame_id=frame.frame_id,
            timestamp_s=frame.timestamp_s,
            payload=output,
        )]
```

`process()` is synchronous in v1, and must return an iterable (possibly empty) of `SignalEvent`s. All events returned for a frame must carry that **same** frame ID/timestamp. `FramePacket.bgr` is the **original unflipped BGR** image; do not mutate it in place. The module itself should internally reset state between independent videos if needed; an optional `handle_command(command) -> bool` handles interactive commands, and an optional `metadata() -> dict` adds reproducibility information.

Use one stable `topic` name per **payload schema** (e.g. `pose.landmarks`, `motion.summary`, `action.tsm`). Ensure payload fields/units are documented; when breaking those schemas, coordinate a new topic name or a version. Do not use `0.0` where the measurement is undefined: propagate readiness/status as the existing outputs do.

### Enable a new module via config ONLY

```yaml
feature_pipeline:
  modules:
    # ... existing modules ...
    - name: mediapipe
      class: modules.pose.mediapipe_adapter:MediaPipeAdapter
      enabled: true
      target_fps: 15  # EXAMPLE ONLY: choose based on profiling
      params:
        model_path: /path/to/pose_landmarker.task
```

Put your class at the configured Python import path. The loader passes `params` as keyword arguments into the constructor. For existing code, `config_section` imports the corresponding existing config section (`recognition`, `tracking`) and optional `params` overwrite them. `target_fps: null` means every decoded frame; `target_fps_from` can refer to an existing config key, such as `scheduling.tsm_target_fps`. Only trusted local modules should be configured: dynamic imports execute their Python code.

The **new topic** automatically appears in `TemporalFeatureStore` and in `signal_events.csv` (`topic`, `frame_id`, `timestamp_s`, `payload_type`). Existing CSV files for action and motion are also retained when those modules are enabled. The generic index intentionally does **not** serialize arbitrary payloads/large dense fields. To persist the full values of a new signal, add a topic-specific logger as a separate application plugin or export data through a suitable layer-4 component in a later phase. **No existing reasoning algorithm automatically understands a new payload.**

## How the existing modules are adapted

| Plugin | Input | Emitted topics | Algorithm changed? |
|---|---|---|---|
| `modules.recognition.tsm_adapter:TSMAdapter` | `FramePacket` | `action.tsm` with original `ActionOutput` | **No** |
| `modules.tracking.optical_flow_adapter:OpticalFlowAdapter` | `FramePacket` | `flow.observation` (`FlowObservation`) and `motion.summary` (`MotionOutput`) | **No** |
| `examples.pose_mock:PoseMock` | `FramePacket` | `pose.mock` | Fake sinusoidal values for **merge architecture testing only**, not MediaPipe |

TSM still has its original 10 architectural caches, 16-inference warmup, 8-logit averaged display score, and **8 Hz** scheduler. The 8 Hz setting comes from existing `scheduling.tsm_target_fps`; never confuse the logit averaging *postprocessing* with the model cache. Optical flow still processes **every frame**; uses unchanged original Farnebäck/corner parameters, tracking epochs and `E(t)` signal definitions. Resetting its tracking reference (`R`) **does not count a rep**. The scheduler handles missed slots without running the same decoded frame multiple times.

## How the store is used (future Stage 3)

```python
recent_motions = engine.store.window('motion.summary', 5.0, 10.0)
last_action = engine.store.latest('action.tsm', now_s=10.0, max_age_s=0.25)

if last_action is None:  # no result / old TSM result, NOT zero probabilities
    ...
else:
    action_output = last_action.payload
    if action_output.ready:
        ...
```

Store retention is **bounded per topic**. Default = 240 events; dense flow = 2 events, to avoid unbounded RAM consumption. A `SignalEvent` is immutable as an envelope but NumPy arrays inside payloads are *not frozen* by Python; consumers must treat payload arrays as read-only and not change them in place. `window()` uses timestamp bounds inclusive. Store does not interpolate, forward-fill, or resample the asynchronous-by-frequency streams. A Stage-3 consumer decides alignment, maximum staleness, and missing-signal policy.

## Run commands

From the project root:

```bash
# Compare original code path with its existing behavior:
python main.py --mode flow --source /path/to/video.mp4 --no-display
python main.py --mode both --source /path/to/video.mp4 --no-display \
    --tsm-dir /path/to/online_demo --checkpoint /path/to/model.pt

# Opt-in NEW config-driven pipeline (default config enables TSM + Flow):
python main.py --mode pipeline --source /path/to/video.mp4 --no-display \
    --tsm-dir /path/to/online_demo --checkpoint /path/to/model.pt

# Same engine with Flow + SYNTHETIC Pose, no torch or TSM checkpoint needed:
python main.py --mode pipeline --config config_pose_demo.yaml \
    --source /path/to/video.mp4 --no-display

# Regression checks (real optical flow, fake TSM used only in tests):
python -m unittest discover -s tests -v
```

The default `--mode tsm` and legacy modes are preserved, so collaborators can compare old/new runs on the **same video**, including original `tsm_inference.csv` and `motion_summary.csv` logs. For an actual TSM run, external architecture source and valid checkpoint are still required (the supplied ZIP does not contain them).

## Limitations before deploying

- No Stage-3 rep counting, segmentation, rest/transition detection, or quality scoring yet.
- Synchronous execution: a slow model can reduce camera responsiveness/throughput. Real async MediaPipe callbacks need a new buffered ingress and a policy for out-of-order events; do **not** force their delayed results to the most recently captured frame.
- `VideoSource` supports deterministic constant-FPS file replay and macOS camera backend exactly as before; real hardware and real TSM checkpoint need testing on the user's machine.
- New topic names and payload schemas need documented ownership during the merge. Generic logging indexes events only; it does not persist full new data.
- Old and new loop code paths currently co-exist intentionally. After regression comparisons, switching the new pipeline to default can be a *separate*, controlled change.
