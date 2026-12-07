import inspect
import math
import os
import queue
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from hezar.models import Model

from database import (
    GateDatabase,
    format_plate_display,
    is_valid_iranian_plate,
    normalize_text,
)


# ==============================================================================
# 1. تنظیمات اصلی هسته LPR (مطابق کالیبراسیون فاز ۳ + iou=0.45)
# ==============================================================================
YOLO_WEIGHTS = r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\plate_detector_yolo26m-trained\weights\best.pt"
VIDEO_SOURCE = 0  # دوربین Camo Studio یا مسیر فایل ویدیویی
REQUEST_CAM_WIDTH = 1920
REQUEST_CAM_HEIGHT = 1080
REQUEST_CAM_FPS = 30

USE_CUDA = torch.cuda.is_available()
YOLO_IMGSZ = 736
YOLO_HALF = USE_CUDA
MOVE_OCR_TO_CUDA = USE_CUDA

TRACK_CONF = 0.25
YOLO_IOU = 0.45             # حذف کادرهای هم‌پوشان لحظه‌ای (نکته باقی‌مانده از فاز ۳)
OCR_MIN_CONF = 0.60
DISPLAY_MIN_CONF = 0.45

MIN_PLATE_WIDTH = 80
MIN_PLATE_HEIGHT = 18
GOOD_PLATE_WIDTH = 110
FRAME_EDGE_MARGIN = 6
CROP_PAD_X_RATIO = 0.035
CROP_PAD_Y_RATIO = 0.04

GATE_LEFT_RATIO = 0.42      # راست به چپ = ورود (IN)
GATE_RIGHT_RATIO = 0.58     # چپ به راست = خروج (OUT)
STITCH_MAX_GAP_FRAMES = 12
STITCH_MAX_DIST_NORM = 0.18
DRAW_TRAIL_POINTS = 20

OCR_FRAME_INTERVAL = 2
OCR_RETRY_INTERVAL = 2
MAX_VOTES_PER_TRACK = 12
MIN_LOCK_SAMPLES = 5
EARLY_LOCK_STREAK = 4
HIGH_CONSENSUS_MIN = 7
HIGH_CONSENSUS_THRESH = 0.90

PLATE_COOLDOWN_SEC = 10.0
COOLDOWN_FAST_LOCK_READS = 2

OCR_AVG_WINDOW = 5
FPS_SMOOTH_WINDOW = 15
STREAM_WIDTH = 960          # عرض بهینه استریم MJPEG در مرورگر (سبک و شفاف)
STREAM_JPEG_QUALITY = 80
CAPTURES_DIR = "captures"


# ==============================================================================
# 2. دریافت غیرمسدودکننده دوربین در Thread مجزا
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

    def is_opened(self) -> bool:
        return self.cap.isOpened()

    def start(self) -> None:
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
            self._new_frame_event.set()

    def read(self, timeout: float = 1.5) -> tuple[bool, np.ndarray | None]:
        if not self.is_live:
            ret, frame = self.cap.read()
            return ret, frame

        if not self._new_frame_event.wait(timeout=timeout):
            return False, None

        with self._lock:
            self._new_frame_event.clear()
            if self._eof and self._latest_seq == self._last_delivered_seq:
                return False, None
            if self._latest_frame is None:
                return False, None
            self._last_delivered_seq = self._latest_seq
            frame = self._latest_frame.copy()

        return True, frame

    def release(self) -> None:
        self._stopped = True
        self._new_frame_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.cap.release()


# ==============================================================================
# 3. Cooldown هوشمند روی زوج (پلاک، جهت)
# ==============================================================================
class PlateCooldownRegistry:
    def __init__(self, cooldown_sec: float):
        self.cooldown_sec = cooldown_sec
        self._last_by_plate_dir: dict[tuple[str, str], float] = {}
        self._last_any_plate: dict[str, float] = {}
        self.in_count = 0
        self.out_count = 0

    def seen_plate_recently(self, plate_text: str, now_ts: float) -> bool:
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

    def register_gate_event(self, plate_text: str, direction: str, now_ts: float) -> bool:
        self._last_any_plate[plate_text] = now_ts
        if self.is_in_cooldown(plate_text, direction, now_ts):
            self._last_by_plate_dir[(plate_text, direction)] = now_ts
            return False

        self._last_by_plate_dir[(plate_text, direction)] = now_ts
        if direction == "IN":
            self.in_count += 1
        elif direction == "OUT":
            self.out_count += 1
        return True


# ==============================================================================
# 4. ساختار وضعیت هر خودرو (رأی‌گیری + مسیر + ذخیره بهترین کراپ)
# ==============================================================================
@dataclass
class PlateTrack:
    track_id: int
    first_seen_frame: int = 0
    first_seen_time: float = 0.0
    last_seen_frame: int = 0
    last_seen_time: float = 0.0
    frames_seen: int = 0

    position_votes: list = field(default_factory=lambda: [defaultdict(float) for _ in range(8)])
    valid_reads: list = field(default_factory=list)
    total_weight: float = 0.0
    best_text: str = ""
    confidence: float = 0.0
    consecutive_same: int = 0
    last_valid_text: str = ""
    last_ocr_frame: int = -999
    max_width_seen: int = 0
    rejected_count: int = 0
    locked: bool = False
    lock_reason: str = ""
    lock_frame: int = -1
    lock_time: float = 0.0

    # نگهداری بهترین تصویر کراپ‌شده برای ارسال به دیتابیس
    best_crop_bgr: np.ndarray | None = None
    best_crop_width: int = 0

    trajectory: list = field(default_factory=list)
    trail_px: deque = field(default_factory=lambda: deque(maxlen=DRAW_TRAIL_POINTS))
    anchor_side: str | None = None
    stitched_anchor: bool = False
    pending_direction: str | None = None
    pending_cross_frame: int = -1
    pending_cross_time: float = 0.0
    pending_dir_method: str = ""
    last_emitted_direction: str | None = None
    last_event_status: str = ""

    def update_best_crop(self, crop_bgr: np.ndarray, plate_width: int) -> None:
        if crop_bgr is not None and crop_bgr.size > 0:
            if self.best_crop_bgr is None or plate_width >= self.best_crop_width:
                self.best_crop_bgr = crop_bgr.copy()
                self.best_crop_width = plate_width

    def record_motion_point(
        self, frame_idx: int, rel_time: float, cx: float, cy: float, w: float, h: float, frame_w: int, frame_h: int
    ) -> tuple[float, float]:
        cx_n = cx / float(frame_w)
        cy_n = cy / float(frame_h)
        self.trajectory.append({"frame": frame_idx, "t": round(rel_time, 4), "cx": round(cx_n, 4), "cy": round(cy_n, 4)})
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

        voted_chars, pos_confs = [], []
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


# ==============================================================================
# 5. ماژول تشخیص جهت ماژولار (Dual-Line Horizontal Hysteresis)
# ==============================================================================
class HorizontalGateDirectionAnalyzer:
    def __init__(self, left_ratio: float, right_ratio: float):
        self.left_ratio = left_ratio
        self.right_ratio = right_ratio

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

        if track.anchor_side is None:
            if zone in ("RIGHT", "LEFT"):
                track.anchor_side = zone
            else:
                stitched = self._try_stitch_anchor(track, cx_norm, cy_norm, frame_idx, all_tracks, active_ids)
                if stitched is not None:
                    track.anchor_side = stitched
                    track.stitched_anchor = True
            return None

        detected_dir = None
        if track.anchor_side == "RIGHT" and zone == "LEFT":
            detected_dir = "IN"
            track.anchor_side = "LEFT"
        elif track.anchor_side == "LEFT" and zone == "RIGHT":
            detected_dir = "OUT"
            track.anchor_side = "RIGHT"

        if detected_dir is not None:
            method = "STITCHED_HYSTERESIS" if track.stitched_anchor else "HYSTERESIS_BAND"
            track.pending_direction = detected_dir
            track.pending_cross_frame = frame_idx
            track.pending_cross_time = now_ts
            track.pending_dir_method = method

        return detected_dir


# ==============================================================================
# 6. رندر فوق‌سریع برچسب فارسی (Patch-Based + Cache) و توابع کمکی مدل
# ==============================================================================
class FastPersianLabelRenderer:
    def __init__(self, font: ImageFont.ImageFont, max_cache: int = 512):
        self.font = font
        self.max_cache = max_cache
        self._cache: dict[tuple[str, tuple[int, int, int]], np.ndarray] = {}
        self._measure_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    def _build_patch(self, text: str, color_rgb: tuple[int, int, int]) -> np.ndarray:
        bbox = self._measure_draw.textbbox((0, 0), text, font=self.font)
        text_w = max(1, bbox[2] - bbox[0])
        text_h = max(1, bbox[3] - bbox[1])
        pad_x, pad_y = 8, 5
        patch_pil = Image.new("RGB", (text_w + pad_x * 2, text_h + pad_y * 2), (16, 16, 16))
        draw = ImageDraw.Draw(patch_pil)
        draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=self.font, fill=color_rgb)
        return cv2.cvtColor(np.array(patch_pil), cv2.COLOR_RGB2BGR)

    def draw_label(self, frame: np.ndarray, x: int, y_bottom: int, text: str, color_rgb: tuple[int, int, int]) -> None:
        key = (text, color_rgb)
        patch = self._cache.get(key)
        if patch is None:
            if len(self._cache) >= self.max_cache:
                self._cache.clear()
            patch = self._build_patch(text, color_rgb)
            self._cache[key] = patch

        ph, pw = patch.shape[:2]
        fh, fw = frame.shape[:2]
        x1 = max(0, min(x, fw - pw))
        y1 = y_bottom - ph
        if y1 < 0:
            y1 = min(fh - ph, y_bottom + 6)
        y1 = max(0, y1)
        x2 = min(fw, x1 + pw)
        y2 = min(fh, y1 + ph)
        if (x2 - x1) > 0 and (y2 - y1) > 0:
            frame[y1:y2, x1:x2] = patch[: (y2 - y1), : (x2 - x1)]


def load_persian_font(size: int = 22) -> ImageFont.ImageFont:
    for path in (r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\arial.ttf", "tahoma.ttf", "arial.ttf"):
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
        if first["text"] is not None:
            return str(first["text"])
    except (KeyError, TypeError, IndexError):
        pass
    if hasattr(first, "text") and first.text is not None:
        return str(first.text)
    return ""


def setup_hezar_ocr(prefer_cuda: bool) -> tuple[object, str, bool]:
    ocr_model = Model.load("hezarai/crnn-fa-license-plate-recognition-v2")
    ocr_model.eval()
    accepts_device_kwarg = "device" in inspect.signature(ocr_model.predict).parameters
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
        except Exception:
            ocr_model.to("cpu")
            target_device = "cpu"

    with torch.inference_mode():
        if accepts_device_kwarg:
            ocr_model.predict(dummy_img, device="cpu")
        else:
            ocr_model.predict(dummy_img)
    return ocr_model, target_device, accepts_device_kwarg


def run_ocr_raw(ocr_model, plate_crop_bgr: np.ndarray, ocr_device: str, accepts_device_kwarg: bool) -> str:
    plate_pil = Image.fromarray(cv2.cvtColor(plate_crop_bgr, cv2.COLOR_BGR2RGB))
    with torch.inference_mode():
        if accepts_device_kwarg:
            ocr_res = ocr_model.predict(plate_pil, device=ocr_device)
        else:
            ocr_res = ocr_model.predict(plate_pil)
    return normalize_text(extract_hezar_text(ocr_res))


def draw_gate_lines(frame: np.ndarray, x_left: int, x_right: int, frame_h: int) -> None:
    cv2.line(frame, (x_left, 0), (x_left, frame_h), (60, 220, 60), 2)
    cv2.line(frame, (x_right, 0), (x_right, frame_h), (0, 155, 255), 2)
    mid_x = (x_left + x_right) // 2
    cv2.rectangle(frame, (mid_x - 135, 10), (mid_x + 135, 42), (18, 18, 18), -1)
    cv2.putText(
        frame, "<< IN (R->L) | OUT (L->R) >>", (mid_x - 126, 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA,
    )


def draw_compact_hud(
    frame: np.ndarray,
    current_fps: float,
    proc_fps: float,
    yolo_ms: float,
    ocr_times_ms: deque,
    in_count: int,
    out_count: int,
) -> None:
    x0, y0 = 12, 12
    cv2.rectangle(frame, (x0, y0), (x0 + 360, y0 + 102), (18, 18, 18), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + 360, y0 + 102), (80, 80, 80), 1)
    fps_color = (80, 255, 100) if current_fps >= 25.0 else ((0, 215, 255) if current_fps >= 15.0 else (70, 70, 255))
    ocr_avg = (sum(ocr_times_ms) / len(ocr_times_ms)) if ocr_times_ms else 0.0
    cv2.putText(frame, f"FPS: {current_fps:4.1f} (Proc: {proc_fps:4.1f})", (x0 + 10, y0 + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, fps_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"YOLO: {yolo_ms:4.1f}ms | OCR Avg: {ocr_avg:4.1f}ms", (x0 + 10, y0 + 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Gate IN: {in_count} | OUT: {out_count}", (x0 + 10, y0 + 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100, 255, 180), 2, cv2.LINE_AA)


def make_status_jpeg(message: str) -> bytes:
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    img[:] = (22, 27, 34)
    cv2.putText(img, message, (60, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (210, 225, 240), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


# ==============================================================================
# 7. سرویس اصلی LPR (اجرا در پس‌زمینه + صف غیرمسدودکننده دیتابیس + استریم MJPEG)
# ==============================================================================
class LPRService:
    def __init__(
        self,
        db: GateDatabase,
        video_source=VIDEO_SOURCE,
        yolo_weights: str = YOLO_WEIGHTS,
        captures_dir: str = CAPTURES_DIR,
    ):
        self.db = db
        self.video_source = video_source
        self.yolo_weights = yolo_weights
        self.captures_dir = captures_dir
        os.makedirs(self.captures_dir, exist_ok=True)

        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._persist_thread: threading.Thread | None = None
        self._persist_queue: queue.Queue = queue.Queue(maxsize=128)

        self._frame_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._frame_lock)
        self._latest_jpeg: bytes = make_status_jpeg("Initializing LPR Engine (YOLO + Hezar)...")
        self._frame_seq = 0
        self._active_stream_clients = 0

        self._stats_lock = threading.Lock()
        self._stats: dict[str, Any] = {
            "running": False,
            "camera_ok": False,
            "status_message": "در حال بارگذاری مدل‌ها...",
            "current_fps": 0.0,
            "proc_fps": 0.0,
            "frame_idx": 0,
            "in_count": 0,
            "out_count": 0,
            "latest_event": None,
        }

    def start(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._persist_thread = threading.Thread(target=self._persistence_loop, daemon=True)
        self._persist_thread.start()
        self._worker_thread = threading.Thread(target=self._lpr_loop, daemon=True)
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._persist_queue.put(None)
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        if self._persist_thread and self._persist_thread.is_alive():
            self._persist_thread.join(timeout=2.0)

    def _update_status(self, **kwargs) -> None:
        with self._stats_lock:
            self._stats.update(kwargs)

    def get_live_stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return dict(self._stats)

    def _publish_jpeg(self, jpeg_bytes: bytes) -> None:
        with self._frame_cond:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def mjpeg_generator(self):
        with self._frame_lock:
            self._active_stream_clients += 1
        last_seq = -1
        try:
            while not self._stop_event.is_set():
                with self._frame_cond:
                    if self._frame_seq == last_seq:
                        self._frame_cond.wait(timeout=0.5)
                    jpeg = self._latest_jpeg
                    last_seq = self._frame_seq
                if jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        finally:
            with self._frame_lock:
                self._active_stream_clients = max(0, self._active_stream_clients - 1)

    def _persistence_loop(self) -> None:
        """ذخیره غیرمسدودکننده کراپ پلاک روی دیسک و ثبت در دیتابیس در ترد مجزا"""
        while True:
            item = self._persist_queue.get()
            if item is None:
                break
            try:
                event_meta, crop_bgr = item
                image_url = None
                if crop_bgr is not None and crop_bgr.size > 0:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    fname = f"cap_{stamp}_{event_meta['direction']}_t{event_meta['track_id']}_{uuid.uuid4().hex[:6]}.jpg"
                    fpath = os.path.join(self.captures_dir, fname)
                    if cv2.imwrite(fpath, crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                        image_url = f"/captures/{fname}"

                result = self.db.handle_gate_event(
                    plate=event_meta["plate"],
                    direction=event_meta["direction"],
                    image_url=image_url,
                    confidence_pct=event_meta["confidence_pct"],
                    track_id=event_meta["track_id"],
                    frame_idx=event_meta["frame_idx"],
                    lock_reason=event_meta["lock_reason"],
                    direction_method=event_meta["direction_method"],
                    trigger_order=event_meta["trigger_order"],
                )
                self._update_status(latest_event=result)
            except Exception as exc:
                print(f"❌ خطا در ذخیره رویداد در دیتابیس: {exc}")

    def _try_emit_gate_event(
        self,
        track: PlateTrack,
        cooldown_registry: PlateCooldownRegistry,
        frame_idx: int,
        now_ts: float,
    ) -> None:
        if not track.locked or track.pending_direction is None:
            return

        direction = track.pending_direction
        cross_frame = track.pending_cross_frame
        method = track.pending_dir_method
        trigger_order = "LOCK_BEFORE_CROSS" if track.lock_frame <= cross_frame else "CROSS_BEFORE_LOCK"

        is_new = cooldown_registry.register_gate_event(track.best_text, direction, now_ts)
        track.last_emitted_direction = direction
        track.pending_direction = None

        if is_new:
            track.last_event_status = f"LOGGED_{direction}"
            crop_copy = track.best_crop_bgr.copy() if track.best_crop_bgr is not None else None
            payload = {
                "plate": track.best_text,
                "direction": direction,
                "confidence_pct": track.confidence * 100.0,
                "track_id": track.track_id,
                "frame_idx": frame_idx,
                "lock_reason": track.lock_reason,
                "direction_method": method,
                "trigger_order": trigger_order,
            }
            try:
                self._persist_queue.put_nowait((payload, crop_copy))
            except queue.Full:
                print("⚠️ صف ذخیره‌سازی پر شد؛ رویداد رد شد.")
            print(f"{'🟢 ورود' if direction == 'IN' else '🟠 خروج'} -> {format_plate_display(track.best_text)} (ID:{track.track_id})")
        else:
            track.last_event_status = f"DUP_{direction}"

    def _lpr_loop(self) -> None:
        if not os.path.exists(self.yolo_weights):
            msg = f"YOLO weights not found: {self.yolo_weights}"
            print(f"❌ {msg}")
            self._update_status(running=False, camera_ok=False, status_message=f"فایل وزن YOLO پیدا نشد")
            self._publish_jpeg(make_status_jpeg("YOLO weights file not found!"))
            return

        yolo_target_device = 0 if USE_CUDA else "cpu"
        self._update_status(status_message="در حال بارگذاری و Warmup مدل‌های YOLO و Hezar...")
        print("⏳ در حال بارگذاری مدل‌های YOLO و Hezar روی GPU...")

        try:
            yolo_model = YOLO(self.yolo_weights)
            dummy = np.zeros((YOLO_IMGSZ, YOLO_IMGSZ, 3), dtype=np.uint8)
            yolo_model.predict(dummy, imgsz=YOLO_IMGSZ, device=yolo_target_device, verbose=False)
            ocr_model, ocr_runtime_device, ocr_accepts_device = setup_hezar_ocr(prefer_cuda=MOVE_OCR_TO_CUDA)
        except Exception as exc:
            print(f"❌ خطا در بارگذاری مدل‌ها: {exc}")
            self._update_status(running=False, status_message=f"خطا در بارگذاری مدل‌ها: {exc}")
            self._publish_jpeg(make_status_jpeg("Error loading AI models!"))
            return

        label_renderer = FastPersianLabelRenderer(font=load_persian_font(size=22))
        cam = FrameSource(self.video_source, REQUEST_CAM_WIDTH, REQUEST_CAM_HEIGHT, REQUEST_CAM_FPS)
        if not cam.is_opened():
            print(f"❌ خطا در باز کردن دوربین/ویدیو: {self.video_source}")
            self._update_status(running=False, camera_ok=False, status_message="دوربین متصل نیست یا در دسترس نیست")
            self._publish_jpeg(make_status_jpeg("Camera not available! Check Camo Studio / VIDEO_SOURCE."))
            return

        frame_w, frame_h = cam.frame_w, cam.frame_h
        x_gate_left = int(frame_w * GATE_LEFT_RATIO)
        x_gate_right = int(frame_w * GATE_RIGHT_RATIO)

        tracks: dict[int, PlateTrack] = {}
        direction_analyzer = HorizontalGateDirectionAnalyzer(GATE_LEFT_RATIO, GATE_RIGHT_RATIO)
        cooldown_registry = PlateCooldownRegistry(cooldown_sec=PLATE_COOLDOWN_SEC)

        frame_timestamps = deque(maxlen=FPS_SMOOTH_WINDOW)
        proc_times_window = deque(maxlen=FPS_SMOOTH_WINDOW)
        ocr_times_ms = deque(maxlen=OCR_AVG_WINDOW)

        cam.start()
        start_time = time.perf_counter()
        frame_idx = 0

        self._update_status(running=True, camera_ok=True, status_message="در حال پایش زنده گیت")
        print(f"✅ موتور فاز ۴ آماده شد | رزولوشن: {frame_w}x{frame_h} | YOLO iou={YOLO_IOU} | پنل روی http://127.0.0.1:8000")

        try:
            while not self._stop_event.is_set():
                ret, frame = cam.read(timeout=1.5)
                if not ret or frame is None:
                    if not cam.is_live:
                        self._update_status(status_message="پایان فایل ویدیویی")
                        break
                    continue

                frame_idx += 1
                proc_t0 = time.perf_counter()

                # ۱. تشخیص و رهگیری با ByteTrack + اعمال iou=0.45
                t0 = time.perf_counter()
                results = yolo_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=TRACK_CONF,
                    iou=YOLO_IOU,
                    imgsz=YOLO_IMGSZ,
                    device=yolo_target_device,
                    verbose=False,
                )
                yolo_ms = (time.perf_counter() - t0) * 1000.0

                draw_queue = []

                # ۲. پردازش پلاک‌ها، جهت و OCR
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

                        plate_w, plate_h = x2 - x1, y2 - y1
                        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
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

                        # ذخیره بهترین کراپ پلاک (با حاشیه امن) برای مستندسازی در دیتابیس
                        is_inside_margin = not (
                            x1 <= FRAME_EDGE_MARGIN
                            or y1 <= FRAME_EDGE_MARGIN
                            or x2 >= (frame_w - FRAME_EDGE_MARGIN)
                            or y2 >= (frame_h - FRAME_EDGE_MARGIN)
                        )
                        plate_crop = None
                        if plate_w >= MIN_PLATE_WIDTH and plate_h >= MIN_PLATE_HEIGHT and is_inside_margin and box_conf >= OCR_MIN_CONF:
                            pad_x = min(14, max(3, int(plate_w * CROP_PAD_X_RATIO)))
                            pad_y = min(10, max(2, int(plate_h * CROP_PAD_Y_RATIO)))
                            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                            cx2, cy2 = min(frame_w, x2 + pad_x), min(frame_h, y2 + pad_y)
                            plate_crop = frame[cy1:cy2, cx1:cx2]
                            track.update_best_crop(plate_crop, plate_w)

                        # بررسی جهت عبور
                        cx_n, cy_n = track.record_motion_point(frame_idx, rel_t, cx, cy, plate_w, plate_h, frame_w, frame_h)
                        direction_analyzer.update(track, cx_n, cy_n, frame_idx, now_ts, tracks, active_ids)

                        if track.locked and track.pending_direction is not None:
                            self._try_emit_gate_event(track, cooldown_registry, frame_idx, now_ts)
                        elif track.locked and track.best_text:
                            cooldown_registry.touch(track.best_text, track.last_emitted_direction, now_ts)

                        if box_conf < DISPLAY_MIN_CONF and not track.best_text:
                            continue

                        # اجرای OCR در صورت نیاز
                        if plate_crop is not None and plate_crop.size > 0 and track.should_run_ocr(frame_idx):
                            track.last_ocr_frame = frame_idx
                            t_ocr = time.perf_counter()
                            candidate_text = run_ocr_raw(ocr_model, plate_crop, ocr_runtime_device, ocr_accepts_device)
                            ocr_times_ms.append((time.perf_counter() - t_ocr) * 1000.0)

                            if is_valid_iranian_plate(candidate_text):
                                was_locked = track.locked
                                vote_ts = time.perf_counter()
                                track.add_vote(candidate_text, plate_w, frame_idx, vote_ts, cooldown_registry)
                                if track.locked and not was_locked and track.pending_direction is not None:
                                    self._try_emit_gate_event(track, cooldown_registry, frame_idx, vote_ts)
                            else:
                                track.rejected_count += 1

                        # رنگ‌بندی و برچسب
                        if track.last_event_status == "LOGGED_IN":
                            color_bgr, color_rgb = (0, 225, 0), (60, 255, 100)
                            label = f"ID:{track_id} | {format_plate_display(track.best_text)} [IN]"
                        elif track.last_event_status == "LOGGED_OUT":
                            color_bgr, color_rgb = (0, 140, 255), (255, 175, 50)
                            label = f"ID:{track_id} | {format_plate_display(track.best_text)} [OUT]"
                        elif track.last_event_status.startswith("DUP_"):
                            color_bgr, color_rgb = (200, 180, 0), (100, 230, 255)
                            label = f"ID:{track_id} | {format_plate_display(track.best_text)} [COOLDOWN]"
                        elif track.locked:
                            color_bgr, color_rgb = (180, 255, 120), (180, 255, 160)
                            label = f"ID:{track_id} | {format_plate_display(track.best_text)} [WAIT-LINE]"
                        elif track.best_text:
                            color_bgr, color_rgb = (0, 200, 255), (255, 220, 0)
                            label = f"ID:{track_id} | {format_plate_display(track.best_text)} ({len(track.valid_reads)}/{MAX_VOTES_PER_TRACK})"
                        else:
                            color_bgr, color_rgb = (255, 160, 0), (120, 200, 255)
                            label = f"ID:{track_id} | SCANNING... ({plate_w}px)"

                        cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2)
                        if len(track.trail_px) >= 2:
                            pts = np.array(track.trail_px, dtype=np.int32).reshape((-1, 1, 2))
                            cv2.polylines(frame, [pts], False, color_bgr, 2, cv2.LINE_AA)
                        draw_queue.append((x1, y1 - 4, color_rgb, label))

                # ۳. رسم باند گیت، برچسب‌ها و HUD
                draw_gate_lines(frame, x_gate_left, x_gate_right, frame_h)
                for lx, ly_bottom, color_rgb, label in draw_queue:
                    label_renderer.draw_label(frame, lx, ly_bottom, label, color_rgb)

                now = time.perf_counter()
                frame_timestamps.append(now)
                current_fps = (
                    (len(frame_timestamps) - 1) / (frame_timestamps[-1] - frame_timestamps[0])
                    if len(frame_timestamps) >= 2 and (frame_timestamps[-1] - frame_timestamps[0]) > 0
                    else 0.0
                )
                proc_ms = (now - proc_t0) * 1000.0
                proc_times_window.append(proc_ms)
                proc_fps = 1000.0 / (sum(proc_times_window) / len(proc_times_window))

                draw_compact_hud(frame, current_fps, proc_fps, yolo_ms, ocr_times_ms, cooldown_registry.in_count, cooldown_registry.out_count)

                # ۴. تولید JPEG فقط در صورت باز بودن پنل در مرورگر
                if self._active_stream_clients > 0:
                    if frame_w > STREAM_WIDTH:
                        scale = STREAM_WIDTH / float(frame_w)
                        stream_frame = cv2.resize(frame, (STREAM_WIDTH, int(frame_h * scale)), interpolation=cv2.INTER_AREA)
                    else:
                        stream_frame = frame
                    ok, buf = cv2.imencode(".jpg", stream_frame, [int(cv2.IMWRITE_JPEG_QUALITY), STREAM_JPEG_QUALITY])
                    if ok:
                        self._publish_jpeg(buf.tobytes())

                if frame_idx % 5 == 0:
                    self._update_status(
                        current_fps=round(current_fps, 1),
                        proc_fps=round(proc_fps, 1),
                        frame_idx=frame_idx,
                        in_count=cooldown_registry.in_count,
                        out_count=cooldown_registry.out_count,
                    )

        finally:
            cam.release()
            self._update_status(running=False, camera_ok=False, status_message="متوقف‌شده")