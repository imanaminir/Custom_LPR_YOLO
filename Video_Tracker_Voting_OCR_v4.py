import csv
import inspect
import json
import math
import os
import platform
import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from hezar.models import Model

try:
    import psutil
except ImportError:
    psutil = None


# ==============================================================================
# 1. تنظیمات اصلی سیستم (Configuration)
# ==============================================================================
YOLO_WEIGHTS = r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\plate_detector_yolo26m-trained\weights\best.pt"

# برای وبکم/Camo عدد 0 و برای فایل ویدیویی مسیر فایل را قرار دهید
VIDEO_SOURCE = 0  # یا: r"input_video.mp4"
REQUEST_CAM_WIDTH = 1920
REQUEST_CAM_HEIGHT = 1080
REQUEST_CAM_FPS = 30
SAVE_OUTPUT = False
VIDEO_OUTPUT = r"output_tracked_voting_v4.mp4"

# تنظیمات سخت‌افزار و مدل‌ها
USE_CUDA = torch.cuda.is_available()
YOLO_IMGSZ = 736            # مطابق سایز آموزش مدل در فاز ۱
YOLO_HALF = USE_CUDA        # FP16 روی GPU
MOVE_OCR_TO_CUDA = USE_CUDA # اجرای Hezar روی GPU

# جداسازی آستانه رهگیری از آستانه OCR
TRACK_CONF = 0.25
OCR_MIN_CONF = 0.60
DISPLAY_MIN_CONF = 0.45

# فیلتر ابعاد و حاشیه امن کراپ
MIN_PLATE_WIDTH = 80
MIN_PLATE_HEIGHT = 18
GOOD_PLATE_WIDTH = 110
FRAME_EDGE_MARGIN = 6
CROP_PAD_X_RATIO = 0.035
CROP_PAD_Y_RATIO = 0.04

# تنظیمات باند تشخیص جهت افقی (راست به چپ = ورود IN | چپ به راست = خروج OUT)
GATE_LEFT_RATIO = 0.42      # خط چپ باند (۴۲٪ عرض تصویر)
GATE_RIGHT_RATIO = 0.58     # خط راست باند (۵۸٪ عرض تصویر)
STITCH_MAX_GAP_FRAMES = 12  # حداکثر فاصله فریم برای ترمیم شکست Track ID داخل باند
STITCH_MAX_DIST_NORM = 0.18 # حداکثر فاصله مکانی نرمال‌شده برای اتصال به ID قبلی
DRAW_TRAIL_POINTS = 20      # تعداد نقاط نمایش ردپای حرکت پلاک روی تصویر

# تنظیمات رأی‌گیری چندفریمی (Positional Voting) و Cooldown
OCR_FRAME_INTERVAL = 2
OCR_RETRY_INTERVAL = 2
MAX_VOTES_PER_TRACK = 12
MIN_LOCK_SAMPLES = 5
EARLY_LOCK_STREAK = 4
HIGH_CONSENSUS_MIN = 7
HIGH_CONSENSUS_THRESH = 0.90

PLATE_COOLDOWN_SEC = 10.0     # پنجره حذف تکرار برای هر زوج (پلاک، جهت)
COOLDOWN_FAST_LOCK_READS = 2  # قفل سریع OCR در صورت شکست ID روی پلاک دیده‌شده اخیر

# تنظیمات نمایش، پرفورمنس و ذخیره گزارش‌ها
WINDOW_NAME = "LPR Tracking + Direction IN/OUT (v4)"
SHOW_PREVIEW = True
DISPLAY_WIDTH = 1280
PRINT_REJECTED_DEBUG = False
OCR_AVG_WINDOW = 5
FPS_SMOOTH_WINDOW = 15
WARMUP_FRAMES = 5
SYNC_CUDA_FOR_PROFILING = True
SAVE_PERF_LOGS = True
SAVE_TRAJECTORIES_JSON = True
PERF_LOG_DIR = "perf_logs"


# ==============================================================================
# 2. نرمال‌سازی و دروازه‌بان ساختار پلاک ایران (Regex Gatekeeper)
# ==============================================================================
VALID_IRAN_LETTERS = "ابپتثجدزژسشصطعفقکگلمنوهی"
PLATE_REGEX = re.compile(rf"^\d{{2}}[{VALID_IRAN_LETTERS}]\d{{5}}$")

NORMALIZATION_MAP = {
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "ي": "ی", "ى": "ی", "ك": "ک",
    "ة": "ه", "ۀ": "ه", "ه‍": "ه", "ە": "ه",
    "آ": "ا", "أ": "ا", "إ": "ا",
    "الف": "ا",
    "معلولین": "ژ",
    "ایران": "",
    " ": "", "-": "", "_": "",
    "\n": "", "\r": "", "\t": "",
    "\u200c": "", "\u200d": "", "\u200e": "", "\u200f": "",
}


def normalize_text(text: str) -> str:
    if not text:
        return ""
    cleaned = str(text)
    for src, dst in NORMALIZATION_MAP.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.strip()


def is_valid_iranian_plate(text: str) -> bool:
    return bool(PLATE_REGEX.match(text))


def format_plate_display(plate: str) -> str:
    if len(plate) == 8:
        return f"{plate[:2]} {plate[2]} {plate[3:6]} | {plate[6:]}"
    return plate


# ==============================================================================
# 3. دریافت غیرمسدودکننده دوربین در ترد مجزا (Threaded Camera Capture)
# ==============================================================================
class FrameSource:
    def __init__(self, source, req_w: int = 1920, req_h: int = 1080, req_fps: int = 30):
        self.source = source
        self.is_live = isinstance(source, int) or str(source).lower().startswith(("rtsp://", "http://", "https://"))
        self.cap = cv2.VideoCapture(source)

        if self.cap.isOpened() and isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
            self.cap.set(cv2.CAP_PROP_FPS, req_fps)

        self.frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if self.cap.isOpened() else 0
        self.frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if self.cap.isOpened() else 0
        raw_fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap.isOpened() else 0.0
        self.reported_fps = raw_fps if (1.0 <= raw_fps <= 120.0) else float(req_fps)

        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._latest_frame = None
        self._latest_seq = 0
        self._last_delivered_seq = 0
        self._stopped = False
        self._eof = False
        self._thread = None

        self.captured_frames = 0
        self.dropped_stale_frames = 0
        self._capture_start_ts = 0.0
        self._capture_end_ts = 0.0

    def is_opened(self) -> bool:
        return self.cap.isOpened()

    def start(self) -> None:
        self._capture_start_ts = time.perf_counter()
        if self.is_live and self.cap.isOpened():
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stopped:
            ret, frame = self.cap.read()
            if not ret:
                with self._lock:
                    self._eof = True
                self._new_frame_event.set()
                break

            with self._lock:
                self._latest_frame = frame
                self._latest_seq += 1
                self.captured_frames += 1
            self._new_frame_event.set()

        self._capture_end_ts = time.perf_counter()

    def read(self, timeout: float = 2.0) -> tuple[bool, np.ndarray | None]:
        if not self.is_live:
            ret, frame = self.cap.read()
            if ret:
                self.captured_frames += 1
            return ret, frame

        got_signal = self._new_frame_event.wait(timeout=timeout)
        if not got_signal:
            return False, None

        with self._lock:
            self._new_frame_event.clear()
            if self._eof and self._latest_seq == self._last_delivered_seq:
                return False, None
            if self._latest_frame is None:
                return False, None

            skipped = max(0, (self._latest_seq - self._last_delivered_seq) - 1)
            self.dropped_stale_frames += skipped
            self._last_delivered_seq = self._latest_seq
            frame = self._latest_frame

        return True, frame

    def get_capture_fps(self) -> float:
        end_ts = self._capture_end_ts if self._capture_end_ts > 0 else time.perf_counter()
        dt = end_ts - self._capture_start_ts
        return round(self.captured_frames / dt, 2) if dt > 0 else 0.0

    def release(self) -> None:
        self._stopped = True
        self._new_frame_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.cap.release()


# ==============================================================================
# 4. لایه ثبت تردد و حذف تکرار هوشمند بر اساس زوج (پلاک، جهت)
# ==============================================================================
class PlateCooldownRegistry:
    """
    Cooldown روی زوج (پلاک، جهت) اعمال می‌شود:
    - تکرار همان جهت طی ۱۰ ثانیه مسدود می‌شود.
    - اگر خودرو وارد شود (IN) و بلافاصله دنده عقب خارج شود (OUT)، خروج ثبت می‌گردد.
    """

    def __init__(self, cooldown_sec: float):
        self.cooldown_sec = cooldown_sec
        self._last_by_plate_dir: dict[tuple[str, str], float] = {}
        self._last_any_plate: dict[str, float] = {}
        self.gate_events: list[dict] = []
        self.in_count = 0
        self.out_count = 0
        self.suppressed_by_dir: dict[str, int] = {"IN": 0, "OUT": 0}

    def seen_plate_recently(self, plate_text: str, now_ts: float) -> bool:
        """برای قفل سریع OCR روی Track IDهای شکسته"""
        last_ts = self._last_any_plate.get(plate_text)
        return (last_ts is not None) and ((now_ts - last_ts) < self.cooldown_sec)

    def is_in_cooldown(self, plate_text: str, direction: str, now_ts: float) -> bool:
        last_ts = self._last_by_plate_dir.get((plate_text, direction))
        return (last_ts is not None) and ((now_ts - last_ts) < self.cooldown_sec)

    def touch(self, plate_text: str, direction: str | None, now_ts: float) -> None:
        if plate_text in self._last_any_plate:
            self._last_any_plate[plate_text] = now_ts
        if direction and (plate_text, direction) in self._last_by_plate_dir:
            self._last_by_plate_dir[(plate_text, direction)] = now_ts

    def register_gate_event(
        self,
        plate_text: str,
        direction: str,
        now_ts: float,
        track_id: int,
        frame_idx: int,
        confidence_pct: float,
        lock_reason: str,
        direction_method: str,
        trigger_order: str,
        post_cross_delay_ms: float,
    ) -> bool:
        """خروجی True یعنی رویداد جدید ثبت شد؛ False یعنی تکراری در پنجره Cooldown بود."""
        self._last_any_plate[plate_text] = now_ts

        if self.is_in_cooldown(plate_text, direction, now_ts):
            self._last_by_plate_dir[(plate_text, direction)] = now_ts
            self.suppressed_by_dir[direction] = self.suppressed_by_dir.get(direction, 0) + 1
            return False

        self._last_by_plate_dir[(plate_text, direction)] = now_ts
        if direction == "IN":
            self.in_count += 1
        elif direction == "OUT":
            self.out_count += 1

        self.gate_events.append({
            "event_index": len(self.gate_events) + 1,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "direction": direction,
            "direction_fa": "ورود" if direction == "IN" else "خروج",
            "frame_idx": frame_idx,
            "track_id": int(track_id),
            "plate": plate_text,
            "formatted_plate": format_plate_display(plate_text),
            "confidence_pct": round(confidence_pct, 1),
            "lock_reason": lock_reason,
            "direction_method": direction_method,
            "trigger_order": trigger_order,
            "post_cross_delay_ms": round(post_cross_delay_ms, 1),
        })
        return True


# ==============================================================================
# 5. ساختار وضعیت هر خودرو (رأی‌گیری + مسیر حرکت + جهت عبور)
# ==============================================================================
@dataclass
class PlateTrack:
    track_id: int
    first_seen_frame: int = 0
    first_seen_time: float = 0.0
    last_seen_frame: int = 0
    last_seen_time: float = 0.0
    frames_seen: int = 0

    # وضعیت رأی‌گیری OCR
    position_votes: list = field(default_factory=lambda: [defaultdict(float) for _ in range(8)])
    valid_reads: list = field(default_factory=list)
    total_weight: float = 0.0
    best_text: str = ""
    confidence: float = 0.0
    consecutive_same: int = 0
    last_valid_text: str = ""
    last_rejected_text: str = ""
    last_ocr_frame: int = -999
    max_width_seen: int = 0
    rejected_count: int = 0
    locked: bool = False
    lock_reason: str = ""
    lock_frame: int = -1
    lock_time: float = 0.0

    # وضعیت حرکت، مسیر و جهت عبور (ورود/خروج)
    trajectory: list = field(default_factory=list)   # نقاط نرمال‌شده برای تحلیل و هوش مصنوعی آینده
    trail_px: deque = field(default_factory=lambda: deque(maxlen=DRAW_TRAIL_POINTS))
    anchor_side: str | None = None                   # "RIGHT" یا "LEFT"
    stitched_anchor: bool = False
    pending_direction: str | None = None             # جهت عبور ثبت‌شده که منتظر قفل OCR (یا صدور) است
    pending_cross_frame: int = -1
    pending_cross_time: float = 0.0
    pending_dir_method: str = ""
    crossed_history: list = field(default_factory=list)
    last_emitted_direction: str | None = None
    last_event_status: str = ""                      # LOGGED_IN / LOGGED_OUT / DUP_IN / DUP_OUT

    def record_motion_point(
        self,
        frame_idx: int,
        rel_time: float,
        cx: float,
        cy: float,
        w: float,
        h: float,
        frame_w: int,
        frame_h: int,
    ) -> tuple[float, float]:
        cx_n = cx / float(frame_w)
        cy_n = cy / float(frame_h)
        w_n = w / float(frame_w)
        h_n = h / float(frame_h)

        if self.trajectory:
            prev = self.trajectory[-1]
            dt = max(1e-4, rel_time - prev["t"])
            vx_n = (cx_n - prev["cx"]) / dt
            vy_n = (cy_n - prev["cy"]) / dt
        else:
            vx_n, vy_n = 0.0, 0.0

        self.trajectory.append({
            "frame": frame_idx,
            "t": round(rel_time, 4),
            "cx": round(cx_n, 4),
            "cy": round(cy_n, 4),
            "w": round(w_n, 4),
            "h": round(h_n, 4),
            "vx": round(vx_n, 4),
            "vy": round(vy_n, 4),
        })
        self.trail_px.append((int(cx), int(cy)))
        return cx_n, cy_n

    def should_run_ocr(self, frame_idx: int) -> bool:
        if self.locked:
            return False
        if self.last_ocr_frame == -999:
            return True
        interval = OCR_FRAME_INTERVAL if len(self.valid_reads) > 0 else OCR_RETRY_INTERVAL
        return (frame_idx - self.last_ocr_frame) >= interval

    def add_vote(
        self,
        plate_text: str,
        plate_width: int,
        frame_idx: int,
        now_ts: float,
        cooldown_registry: PlateCooldownRegistry,
    ) -> None:
        weight = (plate_width / float(MIN_PLATE_WIDTH)) ** 2

        for idx, char in enumerate(plate_text):
            self.position_votes[idx][char] += weight

        self.total_weight += weight
        self.valid_reads.append((plate_text, weight, plate_width))
        if plate_width > self.max_width_seen:
            self.max_width_seen = plate_width

        voted_chars = []
        pos_confs = []
        for idx in range(8):
            best_char, best_w = max(self.position_votes[idx].items(), key=lambda item: item[1])
            voted_chars.append(best_char)
            pos_confs.append(best_w / self.total_weight)

        self.best_text = "".join(voted_chars)
        self.confidence = sum(pos_confs) / 8.0

        if plate_text == self.last_valid_text:
            self.consecutive_same += 1
        else:
            self.consecutive_same = 1
            self.last_valid_text = plate_text

        n = len(self.valid_reads)
        if (
            self.consecutive_same >= COOLDOWN_FAST_LOCK_READS
            and cooldown_registry.seen_plate_recently(self.best_text, now_ts)
        ):
            self.locked = True
            self.lock_reason = "COOLDOWN_FAST_LOCK"
        elif n >= MAX_VOTES_PER_TRACK:
            self.locked = True
            self.lock_reason = "MAX_SAMPLES"
        elif (
            n >= MIN_LOCK_SAMPLES
            and self.consecutive_same >= EARLY_LOCK_STREAK
            and self.max_width_seen >= GOOD_PLATE_WIDTH
        ):
            self.locked = True
            self.lock_reason = "EARLY_STREAK"
        elif n >= HIGH_CONSENSUS_MIN and self.confidence >= HIGH_CONSENSUS_THRESH:
            self.locked = True
            self.lock_reason = "HIGH_CONSENSUS"

        if self.locked and self.lock_frame == -1:
            self.lock_frame = frame_idx
            self.lock_time = now_ts

    def compute_motion_metrics(self) -> dict:
        if not self.trajectory:
            return {
                "points": 0, "dx_norm": 0.0, "dy_norm": 0.0,
                "avg_speed_norm_s": 0.0, "path_length_norm": 0.0,
                "straightness_ratio": 1.0, "width_growth_ratio": 1.0,
            }
        first = self.trajectory[0]
        last = self.trajectory[-1]
        dx = last["cx"] - first["cx"]
        dy = last["cy"] - first["cy"]
        net_disp = math.hypot(dx, dy)
        dt = max(1e-4, last["t"] - first["t"])

        path_len = 0.0
        for i in range(1, len(self.trajectory)):
            p0, p1 = self.trajectory[i - 1], self.trajectory[i]
            path_len += math.hypot(p1["cx"] - p0["cx"], p1["cy"] - p0["cy"])

        straightness = min(1.0, net_disp / path_len) if path_len > 1e-5 else 1.0
        w_growth = (last["w"] / first["w"]) if first["w"] > 1e-5 else 1.0
        avg_speed = (path_len / dt) if len(self.trajectory) > 1 else 0.0

        return {
            "points": len(self.trajectory),
            "start_x": first["cx"],
            "end_x": last["cx"],
            "dx_norm": round(dx, 4),
            "dy_norm": round(dy, 4),
            "avg_speed_norm_s": round(avg_speed, 3),
            "path_length_norm": round(path_len, 4),
            "straightness_ratio": round(straightness, 3),
            "width_growth_ratio": round(w_growth, 3),
        }


# ==============================================================================
# 6. ماژول تشخیص جهت ماژولار (Dual-Line Horizontal Hysteresis)
#    راست به چپ = IN (ورود) | چپ به راست = OUT (خروج)
# ==============================================================================
class HorizontalGateDirectionAnalyzer:
    """
    طراحی ماژولار: در آینده می‌توانید این کلاس را بدون تغییر در بقیه پایپ‌لاین،
    با خط مورب دلخواه، خوشه‌بندی مسیر یا شبکه عصبی مسیر (GRU) جایگزین کنید.
    """

    def __init__(self, left_ratio: float, right_ratio: float):
        self.left_ratio = left_ratio
        self.right_ratio = right_ratio
        self.stitched_anchors_count = 0

    def _get_zone(self, cx_norm: float) -> str:
        if cx_norm >= self.right_ratio:
            return "RIGHT"
        if cx_norm <= self.left_ratio:
            return "LEFT"
        return "MIDDLE"

    def _try_stitch_anchor(
        self,
        track: PlateTrack,
        cx_norm: float,
        cy_norm: float,
        frame_idx: int,
        all_tracks: dict[int, PlateTrack],
        active_ids: set[int],
    ) -> str | None:
        best_dist = STITCH_MAX_DIST_NORM
        best_side = None
        for other_id, other in all_tracks.items():
            if other_id == track.track_id or other_id in active_ids:
                continue
            if other.anchor_side is None or not other.trajectory:
                continue
            gap = frame_idx - other.last_seen_frame
            if gap <= 0 or gap > STITCH_MAX_GAP_FRAMES:
                continue
            last_pt = other.trajectory[-1]
            dist = math.hypot(cx_norm - last_pt["cx"], cy_norm - last_pt["cy"])
            if dist < best_dist:
                best_dist = dist
                best_side = other.anchor_side
        return best_side

    def update(
        self,
        track: PlateTrack,
        cx_norm: float,
        cy_norm: float,
        frame_idx: int,
        now_ts: float,
        all_tracks: dict[int, PlateTrack],
        active_ids: set[int],
    ) -> str | None:
        zone = self._get_zone(cx_norm)

        # تعیین سمت مبدا در اولین مشاهده یا ترمیم شکست ID
        if track.anchor_side is None:
            if zone in ("RIGHT", "LEFT"):
                track.anchor_side = zone
            else:
                stitched = self._try_stitch_anchor(track, cx_norm, cy_norm, frame_idx, all_tracks, active_ids)
                if stitched is not None:
                    track.anchor_side = stitched
                    track.stitched_anchor = True
                    self.stitched_anchors_count += 1
            return None

        # بررسی عبور کامل از باند دوخطه
        detected_dir = None
        if track.anchor_side == "RIGHT" and zone == "LEFT":
            detected_dir = "IN"     # راست به چپ = ورود
            track.anchor_side = "LEFT"
        elif track.anchor_side == "LEFT" and zone == "RIGHT":
            detected_dir = "OUT"    # چپ به راست = خروج
            track.anchor_side = "RIGHT"

        if detected_dir is not None:
            method = "STITCHED_HYSTERESIS" if track.stitched_anchor else "HYSTERESIS_BAND"
            track.pending_direction = detected_dir
            track.pending_cross_frame = frame_idx
            track.pending_cross_time = now_ts
            track.pending_dir_method = method
            track.crossed_history.append({
                "direction": detected_dir,
                "frame": frame_idx,
                "method": method,
            })

        return detected_dir


def try_emit_gate_event(
    track: PlateTrack,
    cooldown_registry: PlateCooldownRegistry,
    frame_idx: int,
    now_ts: float,
) -> tuple[bool, str | None]:
    """
    صدور رویداد گیت تنها زمانی که هر دو شرط برقرار باشند:
    ۱) متن پلاک با رأی‌گیری قفل شده باشد
    ۲) خودرو از باند دوخطه عبور کرده باشد
    """
    if not track.locked or track.pending_direction is None:
        return False, None

    direction = track.pending_direction
    cross_frame = track.pending_cross_frame
    cross_time = track.pending_cross_time
    method = track.pending_dir_method

    if track.lock_frame <= cross_frame:
        trigger_order = "LOCK_BEFORE_CROSS"
        post_cross_delay_ms = 0.0
    else:
        trigger_order = "CROSS_BEFORE_LOCK"
        post_cross_delay_ms = max(0.0, (now_ts - cross_time) * 1000.0)

    is_new = cooldown_registry.register_gate_event(
        plate_text=track.best_text,
        direction=direction,
        now_ts=now_ts,
        track_id=track.track_id,
        frame_idx=frame_idx,
        confidence_pct=track.confidence * 100.0,
        lock_reason=track.lock_reason,
        direction_method=method,
        trigger_order=trigger_order,
        post_cross_delay_ms=post_cross_delay_ms,
    )

    track.last_emitted_direction = direction
    track.pending_direction = None

    dir_fa = "ورود (IN)" if direction == "IN" else "خروج (OUT)"
    if is_new:
        track.last_event_status = f"LOGGED_{direction}"
        print(
            f"{'🟢' if direction == 'IN' else '🟠'} [{dir_fa} #{len(cooldown_registry.gate_events)} | فریم {frame_idx}] "
            f"ID:{track.track_id} -> {format_plate_display(track.best_text)} "
            f"| ترتیب: {trigger_order} | تاخیر پس از خط: {post_cross_delay_ms:.0f}ms | اجماع: {track.confidence*100:.0f}%"
        )
    else:
        track.last_event_status = f"DUP_{direction}"
        print(
            f"♻️ [تکراری {dir_fa} در Cooldown | فریم {frame_idx}] "
            f"ID:{track.track_id} -> {format_plate_display(track.best_text)}"
        )

    return is_new, direction


# ==============================================================================
# 7. موتور رندر فوق‌سریع برچسب فارسی (Patch-Based + Cache)
# ==============================================================================
class FastPersianLabelRenderer:
    def __init__(self, font: ImageFont.ImageFont, max_cache: int = 512):
        self.font = font
        self.max_cache = max_cache
        self._cache: dict[tuple[str, tuple[int, int, int]], np.ndarray] = {}
        self._measure_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        self.cache_hits = 0
        self.cache_misses = 0

    def _build_patch(self, text: str, color_rgb: tuple[int, int, int]) -> np.ndarray:
        bbox = self._measure_draw.textbbox((0, 0), text, font=self.font)
        text_w = max(1, bbox[2] - bbox[0])
        text_h = max(1, bbox[3] - bbox[1])
        pad_x, pad_y = 8, 5
        patch_w = text_w + pad_x * 2
        patch_h = text_h + pad_y * 2

        patch_pil = Image.new("RGB", (patch_w, patch_h), (16, 16, 16))
        draw = ImageDraw.Draw(patch_pil)
        draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=self.font, fill=color_rgb)
        return cv2.cvtColor(np.array(patch_pil), cv2.COLOR_RGB2BGR)

    def draw_label(
        self,
        frame: np.ndarray,
        x: int,
        y_bottom: int,
        text: str,
        color_rgb: tuple[int, int, int],
    ) -> None:
        key = (text, color_rgb)
        patch = self._cache.get(key)
        if patch is None:
            self.cache_misses += 1
            if len(self._cache) >= self.max_cache:
                self._cache.clear()
            patch = self._build_patch(text, color_rgb)
            self._cache[key] = patch
        else:
            self.cache_hits += 1

        ph, pw = patch.shape[:2]
        fh, fw = frame.shape[:2]

        x1 = max(0, min(x, fw - pw))
        y1 = y_bottom - ph
        if y1 < 0:
            y1 = min(fh - ph, y_bottom + 6)
        y1 = max(0, y1)

        x2 = min(fw, x1 + pw)
        y2 = min(fh, y1 + ph)
        copy_w = x2 - x1
        copy_h = y2 - y1
        if copy_w > 0 and copy_h > 0:
            frame[y1:y2, x1:x2] = patch[:copy_h, :copy_w]


# ==============================================================================
# 8. ابزارهای پروفایلینگ، فونت، Hezar روی GPU و رسم گیت/HUD
# ==============================================================================
def sync_cuda() -> None:
    if SYNC_CUDA_FOR_PROFILING and torch.cuda.is_available():
        torch.cuda.synchronize()


def calc_stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "avg": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
    arr = np.array(values, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "avg": round(float(np.mean(arr)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def get_model_device_and_dtype(model) -> tuple[str, str]:
    try:
        p = next(model.parameters())
        return str(p.device), str(p.dtype)
    except Exception:
        return "unknown", "unknown"


def get_yolo_device_and_dtype(yolo_model) -> tuple[str, str]:
    try:
        p = next(yolo_model.model.parameters())
        return str(p.device), str(p.dtype)
    except Exception:
        return str(getattr(yolo_model, "device", "unknown")), "unknown"


def load_persian_font(size: int = 22) -> ImageFont.ImageFont:
    candidate_paths = [
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "tahoma.ttf",
        "arial.ttf",
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def extract_hezar_text(ocr_res) -> str:
    if not ocr_res:
        return ""
    first = ocr_res[0]
    if isinstance(first, str):
        return first
    try:
        val = first["text"]
        if val is not None:
            return str(val)
    except (KeyError, TypeError, IndexError):
        pass
    if hasattr(first, "text") and first.text is not None:
        return str(first.text)
    return ""


def setup_hezar_ocr(prefer_cuda: bool) -> tuple[object, str, bool]:
    ocr_model = Model.load("hezarai/crnn-fa-license-plate-recognition-v2")
    ocr_model.eval()

    predict_params = inspect.signature(ocr_model.predict).parameters
    accepts_device_kwarg = "device" in predict_params

    target_device = "cuda" if (prefer_cuda and torch.cuda.is_available()) else "cpu"
    dummy_img = Image.new("RGB", (180, 44), (200, 200, 200))

    if target_device == "cuda":
        try:
            ocr_model.to("cuda")
            with torch.inference_mode():
                if accepts_device_kwarg:
                    ocr_model.predict(dummy_img, device="cuda")
                else:
                    ocr_model.predict(dummy_img)
            return ocr_model, "cuda", accepts_device_kwarg
        except Exception as exc:
            print(f"⚠️ خطا در اجرای Hezar روی CUDA ({exc})؛ بازگشت ایمن به CPU...")
            ocr_model.to("cpu")
            target_device = "cpu"

    with torch.inference_mode():
        if accepts_device_kwarg:
            ocr_model.predict(dummy_img, device="cpu")
        else:
            ocr_model.predict(dummy_img)
    return ocr_model, target_device, accepts_device_kwarg


def run_ocr_raw(
    ocr_model,
    plate_crop_bgr: np.ndarray,
    ocr_device: str,
    accepts_device_kwarg: bool,
) -> tuple[str, str]:
    plate_pil = Image.fromarray(cv2.cvtColor(plate_crop_bgr, cv2.COLOR_BGR2RGB))
    with torch.inference_mode():
        if accepts_device_kwarg:
            ocr_res = ocr_model.predict(plate_pil, device=ocr_device)
        else:
            ocr_res = ocr_model.predict(plate_pil)
    raw_text = extract_hezar_text(ocr_res)
    return raw_text, normalize_text(raw_text)


def draw_gate_lines(frame: np.ndarray, x_left: int, x_right: int, frame_h: int) -> None:
    """رسم سبک باند دوخطه گیت (بدون addWeighted سنگین روی کل فریم)"""
    # خط چپ (عبور از راست به چپ = IN) -> سبز
    cv2.line(frame, (x_left, 0), (x_left, frame_h), (60, 220, 60), 2)
    # خط راست (عبور از چپ به راست = OUT) -> نارنجی
    cv2.line(frame, (x_right, 0), (x_right, frame_h), (0, 155, 255), 2)

    mid_x = (x_left + x_right) // 2
    cv2.rectangle(frame, (mid_x - 135, 10), (mid_x + 135, 42), (18, 18, 18), -1)
    cv2.putText(
        frame,
        "<< IN (R->L) | OUT (L->R) >>",
        (mid_x - 126, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )


def draw_performance_hud(
    frame: np.ndarray,
    current_fps: float,
    proc_fps: float,
    frame_idx: int,
    yolo_last_ms: float,
    render_last_ms: float,
    ocr_times_ms: deque,
    total_ocr_calls: int,
    in_count: int,
    out_count: int,
) -> None:
    x0, y0 = 12, 12
    box_w, box_h = 415, 138

    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (18, 18, 18), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (85, 85, 85), 1)

    if current_fps >= 25.0:
        fps_color = (80, 255, 100)
    elif current_fps >= 15.0:
        fps_color = (0, 215, 255)
    else:
        fps_color = (70, 70, 255)

    line1 = f"FPS: {current_fps:5.1f} (Proc: {proc_fps:5.1f}) | Fr: {frame_idx}"
    line2 = f"YOLO({YOLO_IMGSZ}): {yolo_last_ms:4.1f}ms | Rnd: {render_last_ms:4.2f}ms"

    if ocr_times_ms:
        avg_ms = sum(ocr_times_ms) / len(ocr_times_ms)
        last_ms = ocr_times_ms[-1]
        line3 = f"OCR Avg ({len(ocr_times_ms)}/{OCR_AVG_WINDOW}): {avg_ms:6.1f} ms | Last: {last_ms:4.1f}ms"
        ocr_color = (255, 220, 90)
    else:
        line3 = f"OCR Avg (0/{OCR_AVG_WINDOW}):    -- ms | Last:   --ms"
        ocr_color = (180, 180, 180)

    line4 = f"OCR Calls: {total_ocr_calls} | Gate IN: {in_count} | OUT: {out_count}"

    cv2.putText(frame, line1, (x0 + 10, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, fps_color, 2, cv2.LINE_AA)
    cv2.putText(frame, line2, (x0 + 10, y0 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, line3, (x0 + 10, y0 + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.52, ocr_color, 2, cv2.LINE_AA)
    cv2.putText(frame, line4, (x0 + 10, y0 + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 255, 180), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        "Band: Right->Left = IN | Left->Right = OUT",
        (x0 + 10, y0 + 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (170, 170, 170),
        1,
        cv2.LINE_AA,
    )


# ==============================================================================
# 9. حلقه اصلی پردازش ویدیو و ثبت تله‌متری
# ==============================================================================
def process_video_lpr(video_source, output_path: str, yolo_weights: str):
    if not os.path.exists(yolo_weights):
        print(f"❌ فایل وزن YOLO پیدا نشد: {yolo_weights}")
        return

    yolo_target_device = 0 if USE_CUDA else "cpu"

    print(f"⏳ بارگذاری و Warmup مدل‌ها (YOLO imgsz={YOLO_IMGSZ}, FP16={YOLO_HALF}, OCR CUDA={MOVE_OCR_TO_CUDA})...")
    t_load_start = time.perf_counter()
    yolo_model = YOLO(yolo_weights)

    dummy_frame = np.zeros((YOLO_IMGSZ, YOLO_IMGSZ, 3), dtype=np.uint8)
    yolo_model.predict(
        dummy_frame,
        imgsz=YOLO_IMGSZ,
        half=YOLO_HALF,
        device=yolo_target_device,
        verbose=False,
    )
    sync_cuda()
    t_yolo_loaded = time.perf_counter()

    ocr_model, ocr_runtime_device, ocr_accepts_device = setup_hezar_ocr(prefer_cuda=MOVE_OCR_TO_CUDA)
    sync_cuda()
    t_ocr_loaded = time.perf_counter()

    font = load_persian_font(size=22)
    label_renderer = FastPersianLabelRenderer(font=font)

    yolo_load_sec = round(t_yolo_loaded - t_load_start, 2)
    ocr_load_sec = round(t_ocr_loaded - t_yolo_loaded, 2)
    yolo_dev, yolo_dtype = get_yolo_device_and_dtype(yolo_model)
    ocr_dev, ocr_dtype = get_model_device_and_dtype(ocr_model)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    cam = FrameSource(video_source, REQUEST_CAM_WIDTH, REQUEST_CAM_HEIGHT, REQUEST_CAM_FPS)
    if not cam.is_opened():
        print(f"❌ خطا در باز کردن منبع ویدیو: {video_source}")
        return

    frame_w, frame_h = cam.frame_w, cam.frame_h
    source_fps = cam.reported_fps
    x_gate_left = int(frame_w * GATE_LEFT_RATIO)
    x_gate_right = int(frame_w * GATE_RIGHT_RATIO)

    print(
        f"✅ آماده به کار | رزولوشن: {frame_w}x{frame_h} ({'ترد مجزا' if cam.is_live else 'فایل ترتیبی'}) "
        f"| YOLO: {yolo_dev} ({yolo_dtype}, imgsz={YOLO_IMGSZ}) | OCR: {ocr_dev} ({ocr_dtype})\n"
        f"🚦 باند گیت افقی: [{x_gate_left}px .. {x_gate_right}px] | راست->چپ: ورود (IN) | چپ->راست: خروج (OUT)"
    )
    print("=" * 84)

    out = None
    if SAVE_OUTPUT and output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, source_fps, (frame_w, frame_h))

    if SHOW_PREVIEW:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        if frame_w > DISPLAY_WIDTH:
            scale = DISPLAY_WIDTH / float(frame_w)
            cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, int(frame_h * scale))
        else:
            cv2.resizeWindow(WINDOW_NAME, frame_w, frame_h)

    tracks: dict[int, PlateTrack] = {}
    direction_analyzer = HorizontalGateDirectionAnalyzer(GATE_LEFT_RATIO, GATE_RIGHT_RATIO)
    cooldown_registry = PlateCooldownRegistry(cooldown_sec=PLATE_COOLDOWN_SEC)

    frame_timestamps = deque(maxlen=FPS_SMOOTH_WINDOW)
    proc_times_window = deque(maxlen=FPS_SMOOTH_WINDOW)
    ocr_times_ms = deque(maxlen=OCR_AVG_WINDOW)

    frame_records: list[dict] = []
    ocr_call_records: list[dict] = []
    cpu_samples: list[float] = []
    ram_mb_samples: list[float] = []

    frame_idx = 0
    frames_with_detections = 0
    total_ocr_calls = 0
    total_ocr_valid = 0
    total_ocr_rejected = 0
    skipped_edge_count = 0
    skipped_low_conf_count = 0
    exit_reason = "EOF_OR_STREAM_ENDED"

    process_handle = psutil.Process(os.getpid()) if psutil else None
    if process_handle:
        process_handle.cpu_percent(interval=None)

    cam.start()
    start_time = time.perf_counter()

    try:
        while True:
            loop_t0 = time.perf_counter()

            # ۱. دریافت تازه‌ترین فریم
            t0 = time.perf_counter()
            ret, frame = cam.read(timeout=2.0)
            read_ms = (time.perf_counter() - t0) * 1000.0
            if not ret or frame is None:
                break

            frame_idx += 1

            # ۲. تشخیص پلاک + رهگیری ByteTrack
            sync_cuda()
            t0 = time.perf_counter()
            results = yolo_model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=TRACK_CONF,
                imgsz=YOLO_IMGSZ,
                half=YOLO_HALF,
                device=yolo_target_device,
                verbose=False,
            )
            sync_cuda()
            yolo_ms = (time.perf_counter() - t0) * 1000.0

            draw_queue = []
            frame_ocr_ms = 0.0
            frame_ocr_calls = 0
            num_plates = 0

            # ۳. پردازش کادرها، مسیر حرکت، جهت عبور و OCR
            if results and results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                confs = results[0].boxes.conf.cpu().numpy().astype(float)
                active_ids = set(int(tid) for tid in track_ids)

                for box, track_id, box_conf in zip(boxes, track_ids, confs):
                    track_id = int(track_id)
                    x1 = max(0, min(int(box[0]), frame_w - 1))
                    y1 = max(0, min(int(box[1]), frame_h - 1))
                    x2 = max(0, min(int(box[2]), frame_w))
                    y2 = max(0, min(int(box[3]), frame_h))

                    plate_w = x2 - x1
                    plate_h = y2 - y1
                    cx = (x1 + x2) * 0.5
                    cy = (y1 + y2) * 0.5

                    now_ts = time.perf_counter()
                    rel_t = now_ts - start_time

                    if track_id not in tracks:
                        tracks[track_id] = PlateTrack(
                            track_id=track_id,
                            first_seen_frame=frame_idx,
                            first_seen_time=now_ts,
                        )
                    track = tracks[track_id]
                    track.last_seen_frame = frame_idx
                    track.last_seen_time = now_ts
                    track.frames_seen += 1
                    if plate_w > track.max_width_seen:
                        track.max_width_seen = plate_w

                    # ثبت نقطه مسیر و بررسی عبور از باند گیت (مستقل از وضعیت OCR)
                    cx_n, cy_n = track.record_motion_point(
                        frame_idx, rel_t, cx, cy, plate_w, plate_h, frame_w, frame_h
                    )
                    direction_analyzer.update(
                        track, cx_n, cy_n, frame_idx, now_ts, tracks, active_ids
                    )

                    # اگر پلاک قبلاً قفل شده بود و الان از خط عبور کرد -> صدور فوری رویداد
                    if track.locked and track.pending_direction is not None:
                        try_emit_gate_event(track, cooldown_registry, frame_idx, now_ts)
                    elif track.locked and track.best_text:
                        cooldown_registry.touch(track.best_text, track.last_emitted_direction, now_ts)

                    if box_conf < DISPLAY_MIN_CONF and not track.best_text:
                        continue

                    num_plates += 1

                    # اجرای OCR در صورت نیاز
                    if (
                        plate_w >= MIN_PLATE_WIDTH
                        and plate_h >= MIN_PLATE_HEIGHT
                        and track.should_run_ocr(frame_idx)
                    ):
                        if box_conf < OCR_MIN_CONF:
                            skipped_low_conf_count += 1
                        elif (
                            x1 <= FRAME_EDGE_MARGIN
                            or y1 <= FRAME_EDGE_MARGIN
                            or x2 >= (frame_w - FRAME_EDGE_MARGIN)
                            or y2 >= (frame_h - FRAME_EDGE_MARGIN)
                        ):
                            skipped_edge_count += 1
                        else:
                            pad_x = min(14, max(3, int(plate_w * CROP_PAD_X_RATIO)))
                            pad_y = min(10, max(2, int(plate_h * CROP_PAD_Y_RATIO)))
                            cx1 = max(0, x1 - pad_x)
                            cy1 = max(0, y1 - pad_y)
                            cx2 = min(frame_w, x2 + pad_x)
                            cy2 = min(frame_h, y2 + pad_y)

                            plate_crop = frame[cy1:cy2, cx1:cx2]
                            if plate_crop.size > 0:
                                track.last_ocr_frame = frame_idx

                                sync_cuda()
                                t_ocr = time.perf_counter()
                                raw_text, candidate_text = run_ocr_raw(
                                    ocr_model,
                                    plate_crop,
                                    ocr_runtime_device,
                                    ocr_accepts_device,
                                )
                                sync_cuda()
                                ocr_ms = (time.perf_counter() - t_ocr) * 1000.0

                                frame_ocr_ms += ocr_ms
                                frame_ocr_calls += 1
                                total_ocr_calls += 1
                                ocr_times_ms.append(ocr_ms)

                                is_valid = is_valid_iranian_plate(candidate_text)
                                ocr_call_records.append({
                                    "frame_idx": frame_idx,
                                    "track_id": track_id,
                                    "ocr_ms": round(ocr_ms, 2),
                                    "crop_w": int(cx2 - cx1),
                                    "crop_h": int(cy2 - cy1),
                                    "box_conf": round(float(box_conf), 3),
                                    "valid_regex": is_valid,
                                })

                                if is_valid:
                                    total_ocr_valid += 1
                                    was_locked = track.locked
                                    vote_ts = time.perf_counter()
                                    track.add_vote(candidate_text, plate_w, frame_idx, vote_ts, cooldown_registry)

                                    if track.locked and not was_locked:
                                        # اگر قبلاً از خط عبور کرده و منتظر قفل OCR بوده -> صدور فوری رویداد
                                        if track.pending_direction is not None:
                                            try_emit_gate_event(track, cooldown_registry, frame_idx, vote_ts)
                                        else:
                                            print(
                                                f"🔒 [قفل پلاک، منتظر عبور | فریم {frame_idx}] "
                                                f"ID:{track_id} -> {format_plate_display(track.best_text)} "
                                                f"(اجماع: {track.confidence*100:.0f}% | {track.lock_reason})"
                                            )
                                else:
                                    total_ocr_rejected += 1
                                    track.rejected_count += 1
                                    if PRINT_REJECTED_DEBUG and candidate_text != track.last_rejected_text:
                                        print(
                                            f"⚠️ [رد Regex | فریم {frame_idx}] ID:{track_id} | "
                                            f"خام: '{raw_text}' -> '{candidate_text}' (طول: {len(candidate_text)})"
                                        )
                                    track.last_rejected_text = candidate_text or "EMPTY"

                    # رنگ‌بندی و متن وضعیت بر اساس قفل OCR + جهت عبور
                    if track.last_event_status == "LOGGED_IN":
                        color_bgr = (0, 225, 0)       # سبز روشن: ورود ثبت‌شده
                        color_rgb = (60, 255, 100)
                        label = f"ID:{track_id} | {format_plate_display(track.best_text)} [IN]"
                    elif track.last_event_status == "LOGGED_OUT":
                        color_bgr = (0, 140, 255)     # نارنجی: خروج ثبت‌شده
                        color_rgb = (255, 175, 50)
                        label = f"ID:{track_id} | {format_plate_display(track.best_text)} [OUT]"
                    elif track.last_event_status.startswith("DUP_"):
                        color_bgr = (200, 180, 0)     # فیروزه‌ای: تکراری در Cooldown
                        color_rgb = (100, 230, 255)
                        tag = track.last_event_status.replace("DUP_", "DUP-")
                        label = f"ID:{track_id} | {format_plate_display(track.best_text)} [{tag}]"
                    elif track.locked:
                        color_bgr = (180, 255, 120)   # سبز ملایم: پلاک قفل شده، منتظر عبور از خط
                        color_rgb = (180, 255, 160)
                        label = f"ID:{track_id} | {format_plate_display(track.best_text)} [WAIT-LINE]"
                    elif track.best_text:
                        color_bgr = (0, 200, 255)     # زرد: در حال رأی‌گیری
                        color_rgb = (255, 220, 0)
                        cross_tag = f" {track.pending_direction}?" if track.pending_direction else ""
                        label = f"ID:{track_id} | {format_plate_display(track.best_text)} ({len(track.valid_reads)}/{MAX_VOTES_PER_TRACK}){cross_tag}"
                    else:
                        color_bgr = (255, 160, 0)     # آبی: در حال اسکن
                        color_rgb = (120, 200, 255)
                        label = f"ID:{track_id} | SCANNING... ({plate_w}px)"

                    # رسم کادر و ردپای حرکت پلاک
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2)
                    if len(track.trail_px) >= 2:
                        pts = np.array(track.trail_px, dtype=np.int32).reshape((-1, 1, 2))
                        cv2.polylines(frame, [pts], False, color_bgr, 2, cv2.LINE_AA)
                    draw_queue.append((x1, y1 - 4, color_rgb, label))

            if num_plates > 0:
                frames_with_detections += 1

            # ۴. رندر باند گیت، برچسب‌های فارسی (تکه‌ای و کش‌شده) و HUD
            t_render = time.perf_counter()
            draw_gate_lines(frame, x_gate_left, x_gate_right, frame_h)
            for lx, ly_bottom, color_rgb, label in draw_queue:
                label_renderer.draw_label(frame, lx, ly_bottom, label, color_rgb)

            now = time.perf_counter()
            frame_timestamps.append(now)
            if len(frame_timestamps) >= 2:
                dt = frame_timestamps[-1] - frame_timestamps[0]
                current_fps = (len(frame_timestamps) - 1) / dt if dt > 0 else 0.0
            else:
                current_fps = 0.0

            avg_proc_ms = (sum(proc_times_window) / len(proc_times_window)) if proc_times_window else 0.0
            proc_fps = (1000.0 / avg_proc_ms) if avg_proc_ms > 0 else 0.0

            render_before_hud_ms = (time.perf_counter() - t_render) * 1000.0
            draw_performance_hud(
                frame,
                current_fps,
                proc_fps,
                frame_idx,
                yolo_ms,
                render_before_hud_ms,
                ocr_times_ms,
                total_ocr_calls,
                cooldown_registry.in_count,
                cooldown_registry.out_count,
            )
            render_ms = (time.perf_counter() - t_render) * 1000.0

            # ۵. نمایش سریع پنجره و خروج فوری با X / Q / ESC
            t_disp = time.perf_counter()
            if out is not None:
                out.write(frame)

            should_exit = False
            if SHOW_PREVIEW:
                if frame_w > DISPLAY_WIDTH:
                    scale = DISPLAY_WIDTH / float(frame_w)
                    preview = cv2.resize(
                        frame,
                        (DISPLAY_WIDTH, int(frame_h * scale)),
                        interpolation=cv2.INTER_NEAREST,
                    )
                else:
                    preview = frame
                cv2.imshow(WINDOW_NAME, preview)

                key = cv2.waitKey(1) & 0xFF
                try:
                    window_visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
                except cv2.error:
                    window_visible = 0

                if window_visible < 1:
                    exit_reason = "WINDOW_CLOSED_X"
                    should_exit = True
                elif key in (ord("q"), ord("Q"), 27):
                    exit_reason = "USER_KEY_EXIT"
                    should_exit = True

            display_ms = (time.perf_counter() - t_disp) * 1000.0
            total_loop_ms = (time.perf_counter() - loop_t0) * 1000.0
            process_only_ms = yolo_ms + frame_ocr_ms + render_ms + display_ms
            proc_times_window.append(process_only_ms)

            if process_handle and (frame_idx % 15 == 0):
                cpu_samples.append(process_handle.cpu_percent(interval=None))
                ram_mb_samples.append(process_handle.memory_info().rss / (1024 * 1024))

            frame_records.append({
                "frame_idx": frame_idx,
                "read_wait_ms": round(read_ms, 2),
                "yolo_ms": round(yolo_ms, 2),
                "ocr_ms": round(frame_ocr_ms, 2),
                "ocr_calls": frame_ocr_calls,
                "render_ms": round(render_ms, 2),
                "display_ms": round(display_ms, 2),
                "process_only_ms": round(process_only_ms, 2),
                "total_loop_ms": round(total_loop_ms, 2),
                "num_plates": num_plates,
                "labels_drawn": len(draw_queue),
            })

            if should_exit:
                break

    except KeyboardInterrupt:
        exit_reason = "KEYBOARD_INTERRUPT"
        print("\n🛑 توقف دستی دریافت شد؛ در حال ذخیره آمارها...")

    finally:
        cam_capture_fps = cam.get_capture_fps()
        cam_captured = cam.captured_frames
        cam_dropped = cam.dropped_stale_frames
        cam.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()

        # ======================================================================
        # 10. محاسبه، چاپ و ذخیره گزارش جامع v4 + فایل مسیرها (Trajectories)
        # ======================================================================
        elapsed = time.perf_counter() - start_time
        wall_fps = frame_idx / elapsed if elapsed > 0 else 0.0

        steady_frames = frame_records[WARMUP_FRAMES:] if len(frame_records) > WARMUP_FRAMES else frame_records

        read_stats = calc_stats([r["read_wait_ms"] for r in steady_frames])
        yolo_stats = calc_stats([r["yolo_ms"] for r in steady_frames])
        ocr_per_frame_stats = calc_stats([r["ocr_ms"] for r in steady_frames])
        render_stats = calc_stats([r["render_ms"] for r in steady_frames])
        render_with_labels_stats = calc_stats([r["render_ms"] for r in steady_frames if r["labels_drawn"] > 0])
        render_no_labels_stats = calc_stats([r["render_ms"] for r in steady_frames if r["labels_drawn"] == 0])
        display_stats = calc_stats([r["display_ms"] for r in steady_frames])
        process_stats = calc_stats([r["process_only_ms"] for r in steady_frames])
        total_loop_stats = calc_stats([r["total_loop_ms"] for r in steady_frames])

        steady_proc_fps = round(1000.0 / process_stats["avg"], 2) if process_stats["avg"] > 0 else 0.0
        steady_wall_fps = round(1000.0 / total_loop_stats["avg"], 2) if total_loop_stats["avg"] > 0 else 0.0

        all_ocr_ms = [c["ocr_ms"] for c in ocr_call_records]
        steady_ocr_ms = all_ocr_ms[1:] if len(all_ocr_ms) > 1 else all_ocr_ms
        ocr_call_stats = calc_stats(all_ocr_ms)
        ocr_call_no_warmup_stats = calc_stats(steady_ocr_ms)

        total_avg_ms = total_loop_stats["avg"] or 1.0
        stage_share_pct = {
            "read_wait_pct": round((read_stats["avg"] / total_avg_ms) * 100, 1),
            "yolo_pct": round((yolo_stats["avg"] / total_avg_ms) * 100, 1),
            "ocr_pct": round((ocr_per_frame_stats["avg"] / total_avg_ms) * 100, 1),
            "render_pct": round((render_stats["avg"] / total_avg_ms) * 100, 1),
            "display_pct": round((display_stats["avg"] / total_avg_ms) * 100, 1),
        }

        gpu_info = {
            "cuda_available": torch.cuda.is_available(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
            "vram_total_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)
            if torch.cuda.is_available()
            else 0.0,
            "vram_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            if torch.cuda.is_available()
            else 0.0,
            "vram_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024**2), 1)
            if torch.cuda.is_available()
            else 0.0,
        }

        tracks_report = []
        trajectories_export = []
        locked_without_crossing = 0
        crossed_without_lock = 0

        for t in sorted(tracks.values(), key=lambda x: x.track_id):
            motion = t.compute_motion_metrics()
            crossed_dirs = [c["direction"] for c in t.crossed_history]

            if t.last_event_status:
                final_status = t.last_event_status
            elif t.locked and not crossed_dirs:
                final_status = "LOCKED_NO_CROSS"
                locked_without_crossing += 1
            elif (not t.locked) and crossed_dirs:
                final_status = "CROSSED_NO_LOCK"
                crossed_without_lock += 1
            else:
                final_status = "INCOMPLETE"

            tracks_report.append({
                "track_id": int(t.track_id),
                "final_plate": t.best_text,
                "formatted_plate": format_plate_display(t.best_text) if t.best_text else "",
                "status": final_status,
                "locked": t.locked,
                "lock_reason": t.lock_reason or "NOT_LOCKED",
                "crossed_directions": crossed_dirs,
                "stitched_anchor": t.stitched_anchor,
                "frames_seen": t.frames_seen,
                "frames_to_lock": (t.lock_frame - t.first_seen_frame) if t.lock_frame != -1 else None,
                "sec_to_lock": round(t.lock_time - t.first_seen_time, 3) if t.lock_frame != -1 else None,
                "valid_reads": len(t.valid_reads),
                "rejected_regex": t.rejected_count,
                "max_width_px": t.max_width_seen,
                "confidence_pct": round(t.confidence * 100.0, 1),
                "motion": motion,
            })

            if len(t.trajectory) >= 2:
                trajectories_export.append({
                    "track_id": int(t.track_id),
                    "plate": t.best_text,
                    "status": final_status,
                    "crossed_directions": crossed_dirs,
                    "stitched_anchor": t.stitched_anchor,
                    "motion_summary": motion,
                    "points": t.trajectory,
                })

        events = cooldown_registry.gate_events
        lock_before_cross = sum(1 for e in events if e["trigger_order"] == "LOCK_BEFORE_CROSS")
        cross_before_lock = sum(1 for e in events if e["trigger_order"] == "CROSS_BEFORE_LOCK")
        post_cross_delays = [e["post_cross_delay_ms"] for e in events if e["trigger_order"] == "CROSS_BEFORE_LOCK"]

        total_cache_ops = label_renderer.cache_hits + label_renderer.cache_misses
        cache_hit_pct = round((label_renderer.cache_hits / total_cache_ops) * 100.0, 1) if total_cache_ops else 0.0

        report_data = {
            "version": "v4_direction_hysteresis_trajectory",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "exit_reason": exit_reason,
            "system_and_models": {
                "os": platform.platform(),
                "python": platform.python_version(),
                "cpu_cores_logical": os.cpu_count(),
                "gpu": gpu_info,
                "yolo_device": yolo_dev,
                "yolo_dtype": yolo_dtype,
                "yolo_imgsz": YOLO_IMGSZ,
                "yolo_half": YOLO_HALF,
                "yolo_load_sec": yolo_load_sec,
                "ocr_device": ocr_dev,
                "ocr_dtype": ocr_dtype,
                "ocr_load_sec": ocr_load_sec,
                "process_cpu_avg_pct": round(float(np.mean(cpu_samples)), 1) if cpu_samples else None,
                "process_ram_avg_mb": round(float(np.mean(ram_mb_samples)), 1) if ram_mb_samples else None,
            },
            "video_and_config": {
                "source": str(video_source),
                "threaded_capture": cam.is_live,
                "resolution": f"{frame_w}x{frame_h}",
                "source_reported_fps": round(source_fps, 2),
                "gate_band_ratios": [GATE_LEFT_RATIO, GATE_RIGHT_RATIO],
                "gate_direction_rule": "RIGHT_TO_LEFT=IN, LEFT_TO_RIGHT=OUT",
                "track_conf": TRACK_CONF,
                "ocr_min_conf": OCR_MIN_CONF,
                "min_plate_width": MIN_PLATE_WIDTH,
                "plate_cooldown_sec": PLATE_COOLDOWN_SEC,
                "ocr_frame_interval": OCR_FRAME_INTERVAL,
            },
            "camera_thread_stats": {
                "camera_actual_capture_fps": cam_capture_fps,
                "frames_captured_by_cam": cam_captured,
                "frames_processed_by_loop": frame_idx,
                "frames_dropped_stale": cam_dropped,
            },
            "overall_performance": {
                "total_frames": frame_idx,
                "frames_with_plates": frames_with_detections,
                "total_duration_sec": round(elapsed, 2),
                "wall_fps_overall": round(wall_fps, 2),
                "steady_wall_fps": steady_wall_fps,
                "steady_processing_capacity_fps": steady_proc_fps,
            },
            "stage_timings_ms_steady": {
                "camera_wait_for_new_frame": read_stats,
                "yolo_and_bytetrack": yolo_stats,
                "ocr_per_frame_avg": ocr_per_frame_stats,
                "render_all_frames": render_stats,
                "render_when_labels_drawn": render_with_labels_stats,
                "render_without_labels": render_no_labels_stats,
                "label_cache_hit_pct": cache_hit_pct,
                "display_and_write": display_stats,
                "total_processing_no_read": process_stats,
                "total_loop_with_read": total_loop_stats,
                "stage_share_of_loop_pct": stage_share_pct,
            },
            "ocr_diagnostics": {
                "total_calls": total_ocr_calls,
                "valid_regex_reads": total_ocr_valid,
                "rejected_regex_reads": total_ocr_rejected,
                "skipped_low_conf": skipped_low_conf_count,
                "skipped_frame_edge": skipped_edge_count,
                "regex_rejection_rate_pct": round((total_ocr_rejected / total_ocr_calls) * 100.0, 1)
                if total_ocr_calls > 0
                else 0.0,
                "first_call_warmup_ms": all_ocr_ms[0] if all_ocr_ms else None,
                "per_call_steady_ms": ocr_call_no_warmup_stats,
                "crop_width_px": calc_stats([c["crop_w"] for c in ocr_call_records]),
            },
            "direction_analytics": {
                "total_gate_events": len(events),
                "total_in": cooldown_registry.in_count,
                "total_out": cooldown_registry.out_count,
                "suppressed_duplicates_in": cooldown_registry.suppressed_by_dir.get("IN", 0),
                "suppressed_duplicates_out": cooldown_registry.suppressed_by_dir.get("OUT", 0),
                "locked_without_crossing": locked_without_crossing,
                "crossed_without_lock": crossed_without_lock,
                "stitched_anchor_recoveries": direction_analyzer.stitched_anchors_count,
                "lock_before_cross_events": lock_before_cross,
                "cross_before_lock_events": cross_before_lock,
                "post_cross_lock_delay_ms": calc_stats(post_cross_delays),
                "events": events,
            },
            "tracking_summary": {
                "total_unique_track_ids": len(tracks),
                "tracks_with_valid_plate": sum(1 for t in tracks.values() if t.best_text),
                "tracks_locked": sum(1 for t in tracks.values() if t.locked),
                "tracks": tracks_report,
            },
        }

        saved_json_path = None
        saved_csv_path = None
        saved_traj_path = None
        if SAVE_PERF_LOGS and frame_idx > 0:
            os.makedirs(PERF_LOG_DIR, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            saved_json_path = os.path.join(PERF_LOG_DIR, f"perf_report_v4_{stamp}.json")
            saved_csv_path = os.path.join(PERF_LOG_DIR, f"perf_frames_v4_{stamp}.csv")

            with open(saved_json_path, "w", encoding="utf-8") as jf:
                json.dump(report_data, jf, ensure_ascii=False, indent=2)

            if frame_records:
                with open(saved_csv_path, "w", encoding="utf-8-sig", newline="") as cf:
                    writer = csv.DictWriter(cf, fieldnames=list(frame_records[0].keys()))
                    writer.writeheader()
                    writer.writerows(frame_records)

            if SAVE_TRAJECTORIES_JSON and trajectories_export:
                saved_traj_path = os.path.join(PERF_LOG_DIR, f"perf_trajectories_v4_{stamp}.json")
                with open(saved_traj_path, "w", encoding="utf-8") as tf:
                    json.dump(
                        {
                            "version": "v4_trajectories",
                            "resolution": f"{frame_w}x{frame_h}",
                            "gate_band_ratios": [GATE_LEFT_RATIO, GATE_RIGHT_RATIO],
                            "rule": "RIGHT_TO_LEFT=IN, LEFT_TO_RIGHT=OUT",
                            "tracks": trajectories_export,
                        },
                        tf,
                        ensure_ascii=False,
                        indent=2,
                    )

        print("\n" + "=" * 84)
        print(
            f"🎬 پایان پردازش v4 ({exit_reason}) | رزولوشن: {frame_w}x{frame_h} | زمان: {elapsed:.1f}s\n"
            f"📷 دوربین واقعی: {cam_capture_fps:.1f} FPS (گرفته‌شده: {cam_captured} | پردازش‌شده: {frame_idx} | ردشده: {cam_dropped})\n"
            f"⚡ Wall FPS: {steady_wall_fps:.1f} | ظرفیت پردازش (Proc FPS): {steady_proc_fps:.1f}"
        )
        print(
            f"🧩 تفکیک زمان هر فریم (میانگین / P95):\n"
            f"   • WaitCam: {read_stats['avg']:6.2f} ms (P95: {read_stats['p95']:6.2f}) [{stage_share_pct['read_wait_pct']}%]\n"
            f"   • YOLO736: {yolo_stats['avg']:6.2f} ms (P95: {yolo_stats['p95']:6.2f}) [{stage_share_pct['yolo_pct']}%]\n"
            f"   • OCR/fr:  {ocr_per_frame_stats['avg']:6.2f} ms (P95: {ocr_per_frame_stats['p95']:6.2f}) [{stage_share_pct['ocr_pct']}%]\n"
            f"   • Render:  {render_stats['avg']:6.2f} ms (با برچسب: {render_with_labels_stats['avg']:.2f} ms | کش: {cache_hit_pct}%) [{stage_share_pct['render_pct']}%]\n"
            f"   • Display: {display_stats['avg']:6.2f} ms (P95: {display_stats['p95']:6.2f}) [{stage_share_pct['display_pct']}%]"
        )
        print(
            f"🚦 آمار گیت | ورود (IN): {cooldown_registry.in_count} | خروج (OUT): {cooldown_registry.out_count} "
            f"| تکراری مسدودشده: IN={cooldown_registry.suppressed_by_dir['IN']}, OUT={cooldown_registry.suppressed_by_dir['OUT']}\n"
            f"   • قفل بدون عبور: {locked_without_crossing} | عبور بدون قفل: {crossed_without_lock} "
            f"| ترمیم ID در باند: {direction_analyzer.stitched_anchors_count}"
        )
        for ev in events:
            print(
                f"   • #{ev['event_index']} [{ev['timestamp']}] {ev['direction_fa']} ({ev['direction']}) "
                f"-> {ev['formatted_plate']} | {ev['trigger_order']} | تاخیر: {ev['post_cross_delay_ms']}ms"
            )
        if saved_json_path:
            print("-" * 84)
            print(f"📄 گزارش جامع v4 (JSON):   {os.path.abspath(saved_json_path)}")
            print(f"📈 دیتای فریم‌به‌فریم (CSV): {os.path.abspath(saved_csv_path)}")
            if saved_traj_path:
                print(f"🧭 دیتای مسیرها (Traj):    {os.path.abspath(saved_traj_path)}")
        print("=" * 84)


if __name__ == "__main__":
    process_video_lpr(VIDEO_SOURCE, VIDEO_OUTPUT, YOLO_WEIGHTS)