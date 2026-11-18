# Single Pipeline: Interfaces & integration

## Motivation

The earlier version had two runtime loops and application-level branches for
specific Stage-2 models. This version uses one loop and dynamically-configured
Stage-4 consumers. Feature algorithms are unchanged.

## Contracts

- **Frame**: `FramePacket(frame_id, timestamp_s, bgr)` from one `VideoSource`.
- **Producer**: a feature module implements `process(frame) -> Iterable[SignalEvent]`.
- **Envelope**: `SignalEvent(topic, frame_id, timestamp_s, payload)`; payload is
  typed by the producer and is not coerced into an untyped global dictionary.
- **Buffer**: `TemporalFeatureStore.add(event)`, `latest(topic)`, and
  `window(topic, start_s, end_s)`; in sync mode, producer events must match
  input frame id/time. Different modules need not produce at the same FPS.
- **Consumer**: `process(FrameContext)` per frame; optionally `close()` and
  `metadata()`. Its context carries the frame, new events, bounded store, and
  read-only-snapshot module counters. A consumer owns its display/log semantics.

```
VideoSource.read()
  -> FeaturePipeline.process_frame(packet)
      -> TimeScheduler checks individual module
      -> FeatureModule.process(packet)
      -> 0..N SignalEvent objects
      -> TemporalFeatureStore.add(event)
  -> FrameContext(packet, events, store, counters)
      -> EventIndexConsumer
      -> TSMCSVConsumer (enabled only if TSM exists)
      -> MotionCSVConsumer (enabled only if optical_flow exists)
      -> MainPreviewConsumer (if display enabled)
      -> FlowPreviewConsumer (if flow module and display enabled)
      -> any future configured consumer
```

## Extension boundaries

- Adding a feature extractor: new module file + config entry, no runner change.
- Adding a renderer/structured logger: new consumer file + config entry,
  no runner change.
- Adding a reasoning algorithm: define a consumer or a future dedicated Stage-3
  plugin that reads topics. Adding a topic **does not teach existing reasoning
  consumers to interpret it**.
- Feature modules are synchronous; asynchronous MediaPipe callback mode would
  require an alternate ingress/queue with timestamp reconciliation.
- `signal_events.csv` deliberately stores only event metadata; large dense
  fields are separately downsampled by the existing flow logger.
- Historical signals are held in bounded RAM buffers, not a persistent database.

## Diagnostics

`python -m unittest discover -s tests -v` covers legacy algorithm behavior,
new scheduling, flow signal identity, two-feature synchronization, dynamic
PoseMock loading, CSV compatibility, and a dynamically configured consumer.

UI keys currently remain in the outer loop (`Q`/`R`), but model-specific
visualization/logging do not. Do not use `R` as a detected rep boundary.
