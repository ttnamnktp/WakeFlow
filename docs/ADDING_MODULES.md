# WakeFlow — Hướng dẫn thêm module qua 4 tầng

**Case study:** Đây là hướng dẫn cách thêm một module tính toán độ sáng màn hình và đếm số lần màn hình bị tối. Ta sẽ cài đặt `PixelMeanModule` (tầng 2) → `DarknessCounter` (tầng 3) → hiển thị/ghi log (tầng 4). 
**Mục tiêu:** Thêm thuật toán mới mà không viết thêm `if pixel_mean` hay `if darkness_counter` trong `main.py` / `app/pipeline_runner.py`.

## 1. Luồng dữ liệu

```mermaid
flowchart TD
    A[Camera / VideoSource] --> B[FramePacket]
    B --> C[FeaturePipeline - Tầng 2]
    C --> D[PixelMeanModule]
    D --> E[SignalEvent: image.pixel_mean]
    E --> F[TemporalFeatureStore]
    E --> G[ReasoningPipeline - Tầng 3]
    F --> G
    G --> H[DarknessCounter]
    H --> I[SignalEvent: decision.darkness]
    I --> F
    E --> J[Consumers - Tầng 4]
    I --> J
    J --> K[MainPreview / CSV / chart tùy chọn]
```

- **Tầng 1:** Tạo `FramePacket(frame_id, timestamp_s, bgr)`; `bgr` là frame gốc, không chỉnh trực tiếp.
- **Tầng 2:** Nhận frame; tạo `SignalEvent` chứa *feature* đo từ ảnh.
- **Tầng 3:** Nhận event mới và có thể đọc lịch sử trong `TemporalFeatureStore`; tạo `SignalEvent` chứa *decision*.
- **Tầng 4:** `consumers` hiển thị, ghi log hoặc vẽ đồ thị; **không tính toán lại feature hay decision**.

`SignalEvent` là hợp đồng truyền dữ liệu chung gồm `topic`, `frame_id`, `timestamp_s`, `payload`. **Payload của từng module vẫn có kiểu riêng.**

## 2. Các file liên quan

**LƯU Ý**: DƯỚI ĐÂY LÀ CẤU TRÚC PROJECT, KHI THÊM MỚI MỘT MODULE, HÃY BỎ QUA CÁC FILES CÓ NOTE `có sẵn` VÀ THÊM HOẶC CHỈNH CÁC FILE CÓ NOTE `MỚI`, `TUỲ CHỌN`, `CHỈNH SỬA HOẶC TẠO MỚI` TRONG CẤU TRÚC PROJECT DƯỚI ĐÂY:

```text
WakeFlow/
├── core/
│   ├── data_types.py               # FramePacket (có sẵn)
│   ├── signal_event.py             # SignalEvent (có sẵn)
│   ├── feature_store.py            # TemporalFeatureStore (có sẵn)
│   ├── module_interface.py         # FeatureModule (có sẵn)
│   ├── module_registry.py          # Registry tầng 2 (có sẵn)
│   ├── pipeline.py                 # FeaturePipeline (có sẵn)
│   ├── reasoning_interface.py      # Hợp đồng tầng 3 (có sẵn)
│   ├── reasoning_registry.py       # Registry tầng 3 (có sẵn)
│   └── reasoning_pipeline.py       # ReasoningPipeline (có sẵn)
├── modules/
│   └── image_stats/
│       ├── __init__.py
│       └── pixel_mean.py           # MỚI: feature tầng 2
├── reasoning/
│   ├── __init__.py
│   └── darkness_counter.py         # MỚI: thuật toán tầng 3
├── app/
│   ├── pipeline_runner.py          # Pipeline (có sẵn)
│   └── consumers/
│       ├── main_preview.py         # Overlay theo topic/field (hạ tầng dùng chung, có sẵn)
│       └── pixel_mean_chart.py     # TÙY CHỌN: đồ thị liên tục
├── tests/
│   └── test_reasoning_demo.py      # TÙY CHỌN: Unit / integration tests
└── config.yaml                     # CHỈNH SỬA HOẶC TẠO MỚI: Khai báo module và consumer
```

**Phân biệt:** `modules/` và `reasoning/` chứa **thuật toán cụ thể**; `core/` chứa **interface, registry, pipeline, store**. Không tạo bản sao của `ReasoningPipeline` cho mỗi thuật toán mới.

## 3. Tầng 2 — Thêm PixelMeanModule

**Tạo thư mục/file (nếu chưa có):**

```bash
mkdir -p modules/image_stats
touch modules/image_stats/__init__.py
touch modules/image_stats/pixel_mean.py
```

**`modules/image_stats/pixel_mean.py`:**

```python
from dataclasses import dataclass
from core.data_types import FramePacket
from core.signal_event import SignalEvent

@dataclass(frozen=True)
class PixelMeanOutput:
    mean_value: float

class PixelMeanModule:
    def process(self, frame: FramePacket) -> list[SignalEvent[PixelMeanOutput]]:
        ### Toàn bộ luồng xử lý
        # Input : Frame ảnh
        # Output : Thông tin cần tính toán (giá trị trung bình các pixel ảnh)
        output = PixelMeanOutput(mean_value=float(frame.bgr.mean()))
        ###

        return [SignalEvent(
            topic="image.pixel_mean",
            frame_id=frame.frame_id,
            timestamp_s=frame.timestamp_s,
            payload=output,
        )]
```

- `PixelMeanOutput`: cấu trúc kết quả **riêng** của module.
- `process(frame)`: thực hiện thuật toán và trả về 0, 1 hoặc nhiều `SignalEvent`.
- `frame.bgr.mean()`: trung bình trên **cả ba kênh B, G, R và mọi pixel**. Đây là chỉ số cường độ trung bình đơn giản, *không* phải phép tính luminance chuẩn.
- Không cần `__init__` nếu module không có tham số hoặc tài nguyên cần khởi tạo.

**Đăng ký trong `config.yaml`**, thêm vào danh sách `feature_pipeline.modules` hiện có (không tạo `feature_pipeline:` thứ hai):

```yaml
feature_pipeline:
  modules:
    # ... các module TSM và optical_flow hiện tại ...
    - name: pixel_mean
      class: modules.image_stats.pixel_mean:PixelMeanModule
      target_fps: null
      enabled: true
```

`target_fps: null` nghĩa là chạy trên mỗi frame đầu vào. Registry nạp class bằng đường dẫn `package.module:ClassName`; scheduler và store tự nhận output. **Không cần thêm nhánh trong runner.**

## 4. Tầng 3 — Thêm DarknessCounter

**Tạo file:** `reasoning/darkness_counter.py` (giữ `reasoning/__init__.py`).

Input của tầng 3 là `ReasoningContext`, có:

```python
context.packet          # FramePacket hiện tại
context.feature_events  # các event MỚI từ tầng 2 ở frame hiện tại
context.store           # lịch sử theo topic, dùng cho các thuật toán cần cửa sổ thời gian
```

Trong project sau refactor, import context từ `core.reasoning_interface`.

**`reasoning/darkness_counter/darkness_counter.py`:**

```python
from dataclasses import dataclass
from core.signal_event import SignalEvent
from core.reasoning_interface import ReasoningContext

@dataclass(frozen=True)
class DarknessOutput:
    dark_count: int
    is_dark: bool
    dark_elapsed_s: float
    count_incremented: bool

class DarknessCounter:
    def __init__(self, threshold=40.0, min_dark_s=3.0,
                 input_topic="image.pixel_mean",
                 output_topic="decision.darkness"):
        if not 0 <= threshold <= 255 or min_dark_s <= 0:
            raise ValueError("Invalid darkness parameters")
        self.threshold = float(threshold)
        self.min_dark_s = float(min_dark_s)
        self.input_topic = input_topic
        self.output_topic = output_topic
        self.dark_count = 0
        self.dark_since_s = None
        self.counted_current_episode = False

    def process(self, context: ReasoningContext):
        observations = [e for e in context.feature_events
                        if e.topic == self.input_topic]
        if not observations:
            return []  # Không coi giá trị cũ là frame mới

        event = observations[-1]
        is_dark = float(event.payload.mean_value) < self.threshold
        duration = 0.0
        triggered = False

        if is_dark:
            if self.dark_since_s is None:
                self.dark_since_s = event.timestamp_s
                self.counted_current_episode = False
            duration = max(0.0, event.timestamp_s - self.dark_since_s)
            if duration >= self.min_dark_s and not self.counted_current_episode:
                self.dark_count += 1
                self.counted_current_episode = True
                triggered = True
        else:
            self.dark_since_s = None
            self.counted_current_episode = False

        return [SignalEvent(
            topic=self.output_topic,
            frame_id=event.frame_id,
            timestamp_s=event.timestamp_s,
            payload=DarknessOutput(self.dark_count, is_dark, duration, triggered),
        )]
```

**Quy tắc:** `mean_value < threshold` là tối; tối từ **3 giây trở lên** thì cộng 1; giữ tối lâu hơn không cộng tiếp. Phải sáng trở lại mới bắt đầu một đợt mới. Dùng `timestamp_s`, **không** đếm số frame. `threshold=40` chỉ là giá trị demo, cần chỉnh theo điều kiện sáng thực tế. Các khoảng mất frame dài khiến không thể bảo đảm tối liên tục tuyệt đối giữa hai quan sát.

**Đăng ký trong `config.yaml`**, ngang cấp với `feature_pipeline` và `consumers`:

```yaml
reasoning_pipeline:
  modules:
    - name: darkness_counter
      class: reasoning.darkness_counter.darkness_counter:DarknessCounter
      enabled: true
      params:
        input_topic: image.pixel_mean
        output_topic: decision.darkness
        threshold: 40.0
        min_dark_s: 3.0
```

`core/reasoning_registry.py` tự tạo instance; `core/reasoning_pipeline.py` gọi `process(context)` và lưu `decision.darkness` vào **cùng** `TemporalFeatureStore`. Không thêm nhánh `if darkness_counter` trong runner.

## 5. ĐỌC THÊM - Kết nối tầng 2 → 3 → 4 (PHẦN NÀY KHÔNG ĐƯỢC CHỈNH SỬA)

Đây là phần hạ tầng đã triển khai trong project; **không phải lặp lại khi thêm module mới**.

```python
# Trong app/pipeline_runner.py, bên trong vòng lặp video:
packet = video.read()
if packet is None:
    break

feature_events = engine.process_frame(packet)                # Tầng 2
reasoning_events = reasoning.process_frame(packet, feature_events)  # Tầng 3
all_events = feature_events + reasoning_events

context = FrameContext(
    packet=packet, events=all_events, store=engine.store,
    module_calls=dict(engine.counts),
)
for _, consumer in consumers:                                # Tầng 4
    consumer.process(context)
```

`reasoning` được khởi tạo **một lần trước vòng lặp**, ví dụ:

```python
from core.reasoning_registry import configured_reasoners
from core.reasoning_pipeline import ReasoningPipeline

reasoners = configured_reasoners(cfg)
reasoning = ReasoningPipeline(reasoners, engine.store)
```

## 6. Tầng 4 — Hiển thị các giá trị bằng consumer có sẵn

`MainPreviewConsumer` hỗ trợ `extra_fields`, vì vậy **không cần tạo consumer mới** chỉ để hiện vài con số. Trong mục `consumers` → `main_preview` của `config.yaml`, thêm `params` (ngang cấp với `params_from`):

```yaml
consumers:
  # ... các consumer khác ...
  - name: main_preview
    class: app.consumers.main_preview:MainPreviewConsumer
    display_only: true
    enabled: true
    params_from:
      mirror_preview: display.mirror_preview
      warmup_frames: recognition.warmup_frames
      classes: recognition.classes
    params:
      extra_fields:
        - {topic: image.pixel_mean, field: mean_value, label: Pixel mean, precision: 1, max_age_s: 1.0}
        - {topic: decision.darkness, field: dark_count, label: Dark count, max_age_s: 1.0}
        - {topic: decision.darkness, field: dark_elapsed_s, label: "Dark duration (s)", precision: 1, max_age_s: 1.0}
```

**Quan trọng:** `params_from` chỉ nhận đường dẫn cấu hình dạng chuỗi (`display.mirror_preview`...), còn `params` nhận trực tiếp cấu trúc/list như `extra_fields`. Đặt `extra_fields` nhầm vào `params_from` gây lỗi `AttributeError: 'list' object has no attribute 'split'`.

Generic overlay đọc `store.latest(topic, now_s=..., max_age_s=...)`, lấy `getattr(event.payload, field)` và vẽ bằng `cv2.putText()`. `max_age_s` ngăn hiển thị tín hiệu đã quá cũ. Kết quả trên Main là `Pixel mean`, `Dark count`, `Dark duration (s)`.

## 7. TÙY CHỌN — Vẽ đồ thị Pixel Mean liên tục

Nếu muốn một đồ thị thay đổi độ sáng theo thời gian như cửa sổ Optical Flow, hãy **tạo consumer tầng 4 mới**, không sửa module đo hay đếm.

**Tạo:** `app/consumers/pixel_mean_chart.py`. Giao diện tương thích registry hiện tại:

```python
from pathlib import Path
import cv2
import numpy as np
from app.consumers.interface import FrameContext

class PixelMeanChartConsumer:
    def __init__(self, *, run_dir: Path, topic="image.pixel_mean", window_s=5.0):
        self.topic = topic
        self.window_s = float(window_s)

    def process(self, context: FrameContext) -> None:
        now = context.packet.timestamp_s
        history = context.store.window(self.topic, max(0.0, now - self.window_s), now)
        canvas = np.zeros((240, 520, 3), dtype=np.uint8)

        # Chuyển dữ liệu (timestamp, mean_value) thành điểm trên biểu đồ
        pts = []
        for event in history:
            value = float(event.payload.mean_value)
            x = int(40 + 440 * (event.timestamp_s - (now - self.window_s)) / self.window_s)
            y = int(205 - 160 * max(0.0, min(255.0, value)) / 255.0)
            pts.append((x, y))
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], False,
                          (0, 255, 255), 2)
        cv2.putText(canvas, "Pixel mean (0-255)", (35, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
        cv2.imshow("WakeFlow - Pixel Mean", canvas)

    def close(self) -> None:
        pass
```

**Đăng ký trong danh sách `consumers`** (cùng cấp với `main_preview`):

```yaml
  - name: pixel_mean_chart
    class: app.consumers.pixel_mean_chart:PixelMeanChartConsumer
    enabled: true
    display_only: true
    requires_modules: [pixel_mean]
    params:
      topic: image.pixel_mean
      window_s: 5.0
```

Consumer registry truyền `run_dir` tự động. `requires_modules` hiện kiểm tra **tên các module tầng 2**; không ghi `[darkness_counter]` nếu chưa mở rộng registry. `--no-display` sẽ bỏ qua consumer `display_only`. Lịch sử đồ thị còn bị giới hạn bởi `feature_pipeline.store.max_events_per_topic` (mặc định 240 sự kiện), nên cửa sổ 5 giây chỉ đủ nếu buffer và tần suất cho phép.

**Phân biệt:** Overlay vài con số → dùng `main_preview.params.extra_fields`; biểu đồ chạy theo thời gian → thêm consumer độc lập. Đây là phần **optional**, không cần cho demo đếm tối hoạt động.

## 8. TÙY CHỌN — Kiểm thử và xác nhận

```bash
python -m compileall -q core modules reasoning app main.py
python -m unittest discover -s tests -v
```

Kiểm thử nên xác nhận: (1) mean của frame nửa đen/nửa trắng = `127.5`; (2) chuỗi tối 4s → sáng → tối 4s tăng count đúng hai lần; (3) thiếu `image.pixel_mean` ở frame hiện tại thì không phát quyết định mới; (4) overlays đọc đúng `topic/field`.

**Lưu ý test:** `test_main_preview_generic_fields` kiểm tra chính xác chuỗi `Dark duration (s): 3.1`. Nếu label trong config viết `Dark duration`, test sẽ fail dù logic đếm đúng. Đồng bộ nhãn test/config hoặc kiểm tra theo label lấy từ config.

Chạy webcam bằng lệnh hiện tại với đường dẫn `--tsm-dir` và `--checkpoint` của bạn. Khi thử: che camera đủ 3 giây → `Dark count` tăng 1, mở sáng → che thêm 3 giây → tăng 2. Có thể tắt TSM/Optical Flow trong config để thử riêng module mới.

Kiểm tra `experiments/run_.../signal_events.csv` có hai topic `image.pixel_mean` và `decision.darkness`. **File `signal_events.csv` chỉ lưu metadata (`topic`, `frame_id`, `timestamp_s`, `payload_type`), không lưu `mean_value` hay `dark_count`**. Muốn lưu giá trị liên tục thì cần consumer CSV riêng.

## 9. Checklist cho thành viên mới khi merge

- [ ] Tầng 2: thêm file trong `modules/`, `process(FramePacket)` trả `SignalEvent` có topic và timestamp chính xác.
- [ ] Đăng ký module ở `feature_pipeline.modules` trong `config.yaml`; khai báo `target_fps` phù hợp.
- [ ] Tầng 3 (nếu cần): thêm file trong `reasoning/`, `process(ReasoningContext)` đọc topic và trả decision event.
- [ ] Đăng ký `reasoning_pipeline.modules` trong file `config.yaml`; dùng `params` để truyền ngưỡng hoặc tên topic.
- [ ] Hiển thị số: chỉ thêm `extra_fields`; hiển thị biểu đồ/skeleton: tạo consumer và đăng ký dưới `consumers`.
- [ ] Viết test dữ liệu tổng hợp, chạy test toàn project, kiểm tra topic trong `signal_events.csv`.
- [ ] **Không sửa `main.py` hay thêm nhánh theo tên thuật toán trong `app/pipeline_runner.py`.**
