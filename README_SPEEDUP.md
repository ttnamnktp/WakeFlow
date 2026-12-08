# WakeFlow E5-S2 speed optimization: one YOLO model for both masks and Fixed ROI

This patch changes only `modules/recognition/kinetics_s2/adapter.py` and adds `tests/test_kinetics_s2_shared_roi.py`. It does not change `main.py`, `core/`, `app/pipeline_runner.py`, or any model weights.

## Optional new config parameter

Under the existing `feature_pipeline.modules[name=kinetics_s2].params`:

```yaml
roi_from_segmentation: true
persistent_tsm_cache: true
hop_frames: 4
```

When `roi_from_segmentation: false` (default), behavior is unchanged: YOLO Detection boxes determine the Fixed ROI; YOLO Segmentation produces masks.

When `roi_from_segmentation: true`, one YOLO-seg run produces both the full-frame person mask and its associated bounding box. The adapter creates a **Fixed ROI across each 16-frame window**, applying the existing filtering, target selection, union, and margin algorithm. The independent YOLO Detection model is not loaded. This may change ROI geometry versus training and can cause target-selection differences in multi-person scenes. Re-check classification quality, especially Push-up and Idle, before accepting it for deployment.

Use the existing profiler:

```bash
WAKEFLOW_PROFILE_S2=1 python main.py --source data/videos/squat_4.mp4
```

With shared-ROI mode, expect `new_det=0`, `new_seg=4`, `new_tsm=4` after warm-up (if `hop_frames: 4`), with Detection time ~0. Actual runtime savings depend on MPS and your video.

Only after benchmarking the above, you can separately try `hop_frames: 2` to spread work into smaller but more frequent updates: each steady-state update handles 2 new YOLO-seg frames and 2 new TSM frames. It **does not halve total work per second**, and YOLO overhead may affect throughput. `hop_frames: 1` is also supported but may be less efficient overall.

Run tests:

```bash
python -m unittest discover -s tests -p 'test_kinetics_s2*.py' -v
```

The included tests use mocked models; they do not prove accuracy or actual MPS latency.
