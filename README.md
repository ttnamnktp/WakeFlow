# WakeFlow — modular alarm / challenge prototype

A runnable **browser proof-of-concept** of a wake-up alarm with configurable chains of tasks. **All user-facing UI is in English.**

## Run

```bash
cd wakeflow_demo
python3 -m http.server 8000
# Open http://localhost:8000 in Chrome/Edge
```

No `pip install` or Node dependencies required. Node 18+ is optional for tests:

```bash
node --test tests/*.test.js
```

Click **Try now** for a simulated alarm. Select and reorder tasks; change the goal of each task. You can also enter a clock time, click **Set alarm**, and **keep browser tab open and computer awake**. The editor saves the configuration in your browser's localStorage. It does **not** install a system alarm, run in the background, or work after the page is closed.

**Working modules**

- `math-keyboard`: finish N addition questions using onscreen keys.
- `tap`: N button taps for fast engine testing.
- `squat`: webcam pose landmarks + knee-angle down/up rep counting (experimental).
- `pushup`: webcam pose landmarks + elbow-angle rep counting (experimental).
- `finger-math`: webcam hand landmarks + count raised fingers 1–4 to answer arithmetic (experimental).

Vision modules use MediaPipe Tasks Vision in the browser, fetched from jsDelivr and Google's model host **only upon activating that task**; internet required on first use. Camera needs localhost or HTTPS and camera permissions. Inference runs on device, but MediaPipe may send telemetry; review its privacy notice before release. This scaffold does not upload camera footage or record video.

## Architecture

```text
wakeflow_demo_en/
  index.html                 configuration + mission UI
  styles.css
  src/
    core/
      task_registry.js       register available challenge plugins
      mission_engine.js      pure ordered task sequence (no UI/model deps)
      alarm_clock.js         browser-only demo scheduler and sound
    tasks/
      math.js                keyboard arithmetic + finger math plugins
      exercise.js            squat and push-up plugins
      tap.js                 no-model testing task
    vision/
      geometry.js            model-agnostic angle, rep and finger calculations
      camera.js              generic video/canvas lifecycle
      providers/mediapipe.js lazy model loader: swap this backend
    ui/
      app.js                 adapter between UI, core, plugins
  tests/
    core.test.js
```

**Plugin interface**: `{ type, title, defaultConfig, description, async mount({host, config, onProgress, onComplete}) -> cleanup }`.

`MissionEngine` never inspects or imports a plugin or vision model. It only stores ordered tasks and knows when to advance. `onComplete()` may be invoked only by the active plugin. `app.js` closes each camera and detaches the old challenge before mounting the next one. A token guards against stale asynchronous model loads.

**To add another task**:

1. Add `src/tasks/jumping_jack.js` exporting `jumpingJack = {type:'jumping-jack', title:'...', defaultConfig:{repetitions:10}, mount(...) {...}}`.
2. Optionally implement a task-specific detector in `src/vision/`, or a new model provider in `src/vision/providers/`. The camera module imports only `createDetector(kind)`, not a specific model type. Separate perception (landmarks/detections) from validation (when to count).
3. Register it in `src/ui/app.js`: `registry.register(jumpingJack)`.
4. Write tests for transitions, counting, no-person frames, restarts, and dropped frames.

No changes to `MissionEngine` or `AlarmSound` required.

## Next steps / production concerns

- Reliable **mobile alarms** require native OS scheduling. Android: `AlarmManager.setAlarmClock()` / exact-alarm policy, plus a real alarm screen and audio/notification integration. Web timers and Web Audio are not reliable when the device sleeps. iOS requires a separate feasibility study of alarm-related OS capabilities.
- For production consider Flutter/Dart UI + native platform integration for reliable alarms, or native Kotlin on Android. Treat this JS prototype as behavior/UX exploration, not as code that automatically ports to a mobile runtime.
- Define `AlarmScheduler`, `AlarmAudio`, `CameraProvider`, `PoseEstimator`, `HandEstimator` as platform-specific ports when migrating.
- Version task configurations (`type`, `version`, `config`), store user presets and alarm schedule separately, and save runtime state for crash recovery.
- Accessibility: allow a clearly labeled emergency stop (included); never trap a user behind physical tasks when unwell, injured, or camera permission is denied.
- No camera accuracy benchmarks are claimed. Thresholds, counting, visibility, occlusion, and hand heuristics need evaluation on real users/video.

## Limits

Camera models, webcam access, browser autoplay and alarm delivery were **not end-to-end verified in the author's execution environment**. Node unit tests cover core deterministic algorithms, not camera inference. Finger counting is a heuristic and may produce incorrect counts. Use for prototyping, not dependable wake-up notifications.
