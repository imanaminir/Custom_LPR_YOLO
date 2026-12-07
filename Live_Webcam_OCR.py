import csv
import inspect
import json
import os
import platform
import re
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

# برای وبکم زنده عدد 0 و برای فایل ویدیویی مسیر فایل را قرار دهید
VIDEO_SOURCE = 0  # یا: r"input_video.mp4"
SAVE_OUTPUT = False
VIDEO_OUTPUT = r"output_tracked_voting_v2.mp4"

# تنظیمات سخت‌افزار و بهینه‌سازی مدل‌ها
USE_CUDA = torch.cuda.is_available()
YOLO_IMGSZ = 736            # مطابق سایز آموزش مدل در فاز ۱
YOLO_HALF = USE_CUDA        # استفاده از FP16 روی Tensor Coreهای کارت گرافیک
MOVE_OCR_TO_CUDA = USE_CUDA # انتقال مدل Hezar به GPU

# جداسازی آستانه رهگیری از آستانه OCR (حل مشکل شکستن Track ID در ByteTrack)
TRACK_CONF = 0.25           # آستانه پایین‌تر برای حفظ پیوستگی Track_ID در حرکت
OCR_MIN_CONF = 0.60         # آستانه بهینه برای ارسال کادر به OCR
DISPLAY_MIN_CONF = 0.45     # حداقل اطمینان برای نمایش کادر روی تصویر

# فیلتر ابعاد و حاشیه امن کراپ (حل مشکل بریده شدن رقم اول و آخر)
MIN_PLATE_WIDTH = 80
MIN_PLATE_HEIGHT = 18
GOOD_PLATE_WIDTH = 110
FRAME_EDGE_MARGIN = 6       # اگر پلاک به لبه تصویر چسبیده باشد (ناقص باشد) به OCR نمی‌رود
CROP_PAD_X_RATIO = 0.035    # ۳.۵٪ حاشیه افقی خام (حداکثر ۱۴ پیکسل)
CROP_PAD_Y_RATIO = 0.04     # ۴٪ حاشیه عمودی خام (حداکثر ۱۰ پیکسل)

# تنظیمات رأی‌گیری چندفریمی (Positional Voting)
OCR_FRAME_INTERVAL = 2      # فاصله بین رأی‌های معتبر
OCR_RETRY_INTERVAL = 2      # فاصله تلاش مجدد بعد از رد Regex (جلوگیری از اسپم روی فریم تار)
MAX_VOTES_PER_TRACK = 12
MIN_LOCK_SAMPLES = 5
EARLY_LOCK_STREAK = 4
HIGH_CONSENSUS_MIN = 7
HIGH_CONSENSUS_THRESH = 0.90

# تنظیمات نمایش، پرفورمنس و ذخیره گزارش‌ها
WINDOW_NAME = "LPR Tracking + Voting (Optimized v2)"
SHOW_PREVIEW = True
DISPLAY_WIDTH = 1280
PRINT_REJECTED_DEBUG = False  # برای خلوت ماندن کنسول False؛ در صورت نیاز True کنید
OCR_AVG_WINDOW = 5
FPS_SMOOTH_WINDOW = 15
WARMUP_FRAMES = 5
SYNC_CUDA_FOR_PROFILING = True
SAVE_PERF_LOGS = True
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
# 3. ساختار رأی‌گیری وزن‌دار کاراکتربه‌کاراکتر (Positional Voting)
# ==============================================================================
@dataclass
class PlateTrack:
    track_id: int
    first_seen_frame: int = 0
    first_seen_time: float = 0.0
    last_seen_frame: int = 0
    frames_seen: int = 0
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

    def should_run_ocr(self, frame_idx: int) -> bool:
        if self.locked:
            return False
        if self.last_ocr_frame == -999:
            return True
        interval = OCR_FRAME_INTERVAL if len(self.valid_reads) > 0 else OCR_RETRY_INTERVAL
        return (frame_idx - self.last_ocr_frame) >= interval

    def add_vote(self, plate_text: str, plate_width: int, frame_idx: int, now_ts: float) -> None:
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
        if n >= MAX_VOTES_PER_TRACK:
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
# 4. موتور رندر فوق‌سریع برچسب فارسی (Patch-Based + Cache)
# ==============================================================================
class FastPersianLabelRenderer:
    """
    به جای تبدیل کل فریم 2K به PIL، فقط مستطیل کوچک برچسب را یک‌بار رندر و کش می‌کند
    و مستقیماً روی آرایه OpenCV می‌چسباند (کاهش زمان رندر از ~22ms به <0.3ms).
    """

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

        # محاسبه جایگاه امن داخل ابعاد فریم (بدون خروج از کادر)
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
# 5. ابزارهای پروفایلینگ، فونت، Hezar روی GPU و HUD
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


def load_persian_font(size: int = 24) -> ImageFont.ImageFont:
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
    """بارگذاری مدل Hezar، انتقال ایمن به GPU و تست Warmup"""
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
    """ارسال کراپ خام و رنگی به مدل Hezar با inference_mode"""
    plate_pil = Image.fromarray(cv2.cvtColor(plate_crop_bgr, cv2.COLOR_BGR2RGB))
    with torch.inference_mode():
        if accepts_device_kwarg:
            ocr_res = ocr_model.predict(plate_pil, device=ocr_device)
        else:
            ocr_res = ocr_model.predict(plate_pil)
    raw_text = extract_hezar_text(ocr_res)
    return raw_text, normalize_text(raw_text)


def draw_performance_hud(
    frame: np.ndarray,
    current_fps: float,
    proc_fps: float,
    frame_idx: int,
    yolo_last_ms: float,
    render_last_ms: float,
    ocr_times_ms: deque,
    total_ocr_calls: int,
) -> None:
    x0, y0 = 12, 12
    box_w, box_h = 385, 114

    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (18, 18, 18), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (85, 85, 85), 1)

    if current_fps >= 25.0:
        fps_color = (80, 255, 100)
    elif current_fps >= 15.0:
        fps_color = (0, 215, 255)
    else:
        fps_color = (70, 70, 255)

    line1 = f"FPS: {current_fps:5.1f} (Proc: {proc_fps:5.1f}) | Fr: {frame_idx}"
    line2 = f"YOLO: {yolo_last_ms:4.1f} ms | Render: {render_last_ms:4.2f} ms"

    if ocr_times_ms:
        avg_ms = sum(ocr_times_ms) / len(ocr_times_ms)
        last_ms = ocr_times_ms[-1]
        line3 = f"OCR Avg ({len(ocr_times_ms)}/{OCR_AVG_WINDOW}): {avg_ms:6.1f} ms"
        line4 = f"OCR Last: {last_ms:5.1f} ms | Calls: {total_ocr_calls}"
        ocr_color = (255, 220, 90)
    else:
        line3 = f"OCR Avg (0/{OCR_AVG_WINDOW}):    -- ms"
        line4 = f"OCR Last:    -- ms | Calls: {total_ocr_calls}"
        ocr_color = (180, 180, 180)

    cv2.putText(frame, line1, (x0 + 10, y0 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, fps_color, 2, cv2.LINE_AA)
    cv2.putText(frame, line2, (x0 + 10, y0 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, line3, (x0 + 10, y0 + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.56, ocr_color, 2, cv2.LINE_AA)
    cv2.putText(frame, line4, (x0 + 10, y0 + 101), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 210, 210), 1, cv2.LINE_AA)


# ==============================================================================
# 6. حلقه اصلی پردازش ویدیو و ثبت تله‌متری
# ==============================================================================
def process_video_lpr(video_source, output_path: str, yolo_weights: str):
    if not os.path.exists(yolo_weights):
        print(f"❌ فایل وزن YOLO پیدا نشد: {yolo_weights}")
        return

    yolo_target_device = 0 if USE_CUDA else "cpu"

    print("⏳ در حال بارگذاری و Warmup مدل‌های YOLO (FP16) و Hezar (CUDA)...")
    t_load_start = time.perf_counter()
    yolo_model = YOLO(yolo_weights)

    # Warmup برای انتقال فوری YOLO به GPU و ثبت دقیق دستگاه واقعی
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

    font = load_persian_font(size=24)
    label_renderer = FastPersianLabelRenderer(font=font)

    yolo_load_sec = round(t_yolo_loaded - t_load_start, 2)
    ocr_load_sec = round(t_ocr_loaded - t_yolo_loaded, 2)
    yolo_dev, yolo_dtype = get_yolo_device_and_dtype(yolo_model)
    ocr_dev, ocr_dtype = get_model_device_and_dtype(ocr_model)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(
        f"✅ آماده به کار | YOLO: {yolo_dev} ({yolo_dtype}, imgsz={YOLO_IMGSZ}, {yolo_load_sec}s) "
        f"| OCR: {ocr_dev} ({ocr_dtype}, {ocr_load_sec}s)"
    )
    print("=" * 78)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"❌ خطا در باز کردن منبع ویدیو: {video_source}")
        return

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    source_fps = raw_fps if (1.0 <= raw_fps <= 120.0) else 30.0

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

    start_time = time.perf_counter()

    try:
        while cap.isOpened():
            loop_t0 = time.perf_counter()

            # ۱. خواندن فریم
            t0 = time.perf_counter()
            ret, frame = cap.read()
            read_ms = (time.perf_counter() - t0) * 1000.0
            if not ret:
                break

            frame_idx += 1

            # ۲. تشخیص پلاک + رهگیری ByteTrack (با FP16 و آستانه 0.25 برای حفظ ID)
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

            # ۳. پردازش کادرها و اجرای OCR
            if results and results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                confs = results[0].boxes.conf.cpu().numpy().astype(float)

                for box, track_id, box_conf in zip(boxes, track_ids, confs):
                    x1 = max(0, min(int(box[0]), frame_w - 1))
                    y1 = max(0, min(int(box[1]), frame_h - 1))
                    x2 = max(0, min(int(box[2]), frame_w))
                    y2 = max(0, min(int(box[3]), frame_h))

                    plate_w = x2 - x1
                    plate_h = y2 - y1

                    now_ts = time.perf_counter()
                    if track_id not in tracks:
                        tracks[track_id] = PlateTrack(
                            track_id=track_id,
                            first_seen_frame=frame_idx,
                            first_seen_time=now_ts,
                        )
                    track = tracks[track_id]
                    track.last_seen_frame = frame_idx
                    track.frames_seen += 1
                    if plate_w > track.max_width_seen:
                        track.max_width_seen = plate_w

                    # نمایش ندادن کادرهای خیلی ضعیف که هنوز سابقه‌ای ندارند
                    if box_conf < DISPLAY_MIN_CONF and not track.best_text:
                        continue

                    num_plates += 1

                    # بررسی صلاحیت ارسال به OCR
                    if (
                        plate_w >= MIN_PLATE_WIDTH
                        and plate_h >= MIN_PLATE_HEIGHT
                        and track.should_run_ocr(frame_idx)
                    ):
                        # فیلتر ۱: اطمینان YOLO برای OCR (جداسازی از آستانه رهگیری)
                        if box_conf < OCR_MIN_CONF:
                            skipped_low_conf_count += 1
                        # فیلتر ۲: جلوگیری از خواندن پلاک‌هایی که هنوز به لبه کادر چسبیده‌اند
                        elif (
                            x1 <= FRAME_EDGE_MARGIN
                            or y1 <= FRAME_EDGE_MARGIN
                            or x2 >= (frame_w - FRAME_EDGE_MARGIN)
                            or y2 >= (frame_h - FRAME_EDGE_MARGIN)
                        ):
                            skipped_edge_count += 1
                        else:
                            # اعمال حاشیه امن (Padding) برای جلوگیری از قیچی شدن رقم اول و آخر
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
                                    "track_id": int(track_id),
                                    "ocr_ms": round(ocr_ms, 2),
                                    "crop_w": int(cx2 - cx1),
                                    "crop_h": int(cy2 - cy1),
                                    "box_conf": round(float(box_conf), 3),
                                    "valid_regex": is_valid,
                                })

                                if is_valid:
                                    total_ocr_valid += 1
                                    was_locked = track.locked
                                    track.add_vote(candidate_text, plate_w, frame_idx, time.perf_counter())

                                    if track.locked and not was_locked:
                                        print(
                                            f"🔒 [فریم {frame_idx}] ID:{track_id} قفل شد -> "
                                            f"{format_plate_display(track.best_text)} "
                                            f"(رای: {len(track.valid_reads)} | اجماع: {track.confidence*100:.1f}% | دلیل: {track.lock_reason})"
                                        )
                                else:
                                    total_ocr_rejected += 1
                                    track.rejected_count += 1
                                    if PRINT_REJECTED_DEBUG and candidate_text != track.last_rejected_text:
                                        print(
                                            f"⚠️ [رد Regex | فریم {frame_idx}] ID:{track_id} | "
                                            f"خام: '{raw_text}' -> نرمال‌شده: '{candidate_text}' (طول: {len(candidate_text)})"
                                        )
                                    track.last_rejected_text = candidate_text or "EMPTY"

                    if track.locked:
                        color_bgr = (0, 210, 0)
                        color_rgb = (0, 255, 100)
                        label = f"ID:{track_id} | {format_plate_display(track.best_text)} [OK {track.confidence*100:.0f}%]"
                    elif track.best_text:
                        color_bgr = (0, 200, 255)
                        color_rgb = (255, 220, 0)
                        label = f"ID:{track_id} | {format_plate_display(track.best_text)} ({len(track.valid_reads)}/{MAX_VOTES_PER_TRACK})"
                    else:
                        color_bgr = (255, 160, 0)
                        color_rgb = (120, 200, 255)
                        label = f"ID:{track_id} | SCANNING... ({plate_w}px)"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2)
                    draw_queue.append((x1, y1 - 4, color_rgb, label))

            if num_plates > 0:
                frames_with_detections += 1

            # ۴. رندر فوق‌سریع تکه‌ای برچسب‌های فارسی + HUD
            t_render = time.perf_counter()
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
            )
            render_ms = (time.perf_counter() - t_render) * 1000.0

            # ۵. نمایش پنجره و خروج فوری با X / Q / ESC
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
                        interpolation=cv2.INTER_LINEAR,
                    )
                else:
                    preview = frame
                cv2.imshow(WINDOW_NAME, preview)

                key = cv2.waitKey(1) & 0xFF
                window_visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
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
                "read_ms": round(read_ms, 2),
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
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()

        # ======================================================================
        # 7. محاسبه، چاپ و ذخیره گزارش جامع پرفورمنس
        # ======================================================================
        elapsed = time.perf_counter() - start_time
        wall_fps = frame_idx / elapsed if elapsed > 0 else 0.0

        steady_frames = frame_records[WARMUP_FRAMES:] if len(frame_records) > WARMUP_FRAMES else frame_records

        read_stats = calc_stats([r["read_ms"] for r in steady_frames])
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
            "read_pct": round((read_stats["avg"] / total_avg_ms) * 100, 1),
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
        for t in sorted(tracks.values(), key=lambda x: x.track_id):
            tracks_report.append({
                "track_id": int(t.track_id),
                "final_plate": t.best_text,
                "formatted_plate": format_plate_display(t.best_text) if t.best_text else "",
                "locked": t.locked,
                "lock_reason": t.lock_reason or "NOT_LOCKED",
                "frames_seen": t.frames_seen,
                "frames_to_lock": (t.lock_frame - t.first_seen_frame) if t.lock_frame != -1 else None,
                "sec_to_lock": round(t.lock_time - t.first_seen_time, 3) if t.lock_frame != -1 else None,
                "valid_reads": len(t.valid_reads),
                "rejected_regex": t.rejected_count,
                "max_width_px": t.max_width_seen,
                "confidence_pct": round(t.confidence * 100.0, 1),
            })

        total_cache_ops = label_renderer.cache_hits + label_renderer.cache_misses
        cache_hit_pct = round((label_renderer.cache_hits / total_cache_ops) * 100.0, 1) if total_cache_ops else 0.0

        report_data = {
            "version": "v2_optimized",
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
                "resolution": f"{frame_w}x{frame_h}",
                "source_reported_fps": round(source_fps, 2),
                "save_output": SAVE_OUTPUT,
                "show_preview": SHOW_PREVIEW,
                "track_conf": TRACK_CONF,
                "ocr_min_conf": OCR_MIN_CONF,
                "min_plate_width": MIN_PLATE_WIDTH,
                "crop_pad_x_ratio": CROP_PAD_X_RATIO,
                "crop_pad_y_ratio": CROP_PAD_Y_RATIO,
                "frame_edge_margin": FRAME_EDGE_MARGIN,
                "ocr_frame_interval": OCR_FRAME_INTERVAL,
                "ocr_retry_interval": OCR_RETRY_INTERVAL,
                "max_votes_per_track": MAX_VOTES_PER_TRACK,
                "warmup_frames_excluded": WARMUP_FRAMES,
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
                "camera_or_video_read": read_stats,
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
                "per_call_all_ms": ocr_call_stats,
                "per_call_steady_ms": ocr_call_no_warmup_stats,
                "crop_width_px": calc_stats([c["crop_w"] for c in ocr_call_records]),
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
        if SAVE_PERF_LOGS and frame_idx > 0:
            os.makedirs(PERF_LOG_DIR, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            saved_json_path = os.path.join(PERF_LOG_DIR, f"perf_report_v2_{stamp}.json")
            saved_csv_path = os.path.join(PERF_LOG_DIR, f"perf_frames_v2_{stamp}.csv")

            with open(saved_json_path, "w", encoding="utf-8") as jf:
                json.dump(report_data, jf, ensure_ascii=False, indent=2)

            if frame_records:
                with open(saved_csv_path, "w", encoding="utf-8-sig", newline="") as cf:
                    writer = csv.DictWriter(cf, fieldnames=list(frame_records[0].keys()))
                    writer.writeheader()
                    writer.writerows(frame_records)

        print("\n" + "=" * 78)
        print(
            f"🎬 پایان پردازش ({exit_reason}) | فریم‌ها: {frame_idx} | زمان: {elapsed:.1f}s\n"
            f"⚡ Wall FPS: {steady_wall_fps:.1f} | ظرفیت پردازش بدون انتظار دوربین (Proc FPS): {steady_proc_fps:.1f}"
        )
        print(
            f"🧩 تفکیک زمان هر فریم (میانگین / P95):\n"
            f"   • Read:    {read_stats['avg']:6.2f} ms (P95: {read_stats['p95']:6.2f}) [{stage_share_pct['read_pct']}%]\n"
            f"   • YOLO:    {yolo_stats['avg']:6.2f} ms (P95: {yolo_stats['p95']:6.2f}) [{stage_share_pct['yolo_pct']}%]\n"
            f"   • OCR/fr:  {ocr_per_frame_stats['avg']:6.2f} ms (P95: {ocr_per_frame_stats['p95']:6.2f}) [{stage_share_pct['ocr_pct']}%]\n"
            f"   • Render:  {render_stats['avg']:6.2f} ms (با برچسب: {render_with_labels_stats['avg']:.2f} ms | کش: {cache_hit_pct}%) [{stage_share_pct['render_pct']}%]\n"
            f"   • Display: {display_stats['avg']:6.2f} ms (P95: {display_stats['p95']:6.2f}) [{stage_share_pct['display_pct']}%]"
        )
        if total_ocr_calls > 0:
            print(
                f"🔤 آمار هر اجرای OCR ({ocr_dev}) | تعداد: {total_ocr_calls} | "
                f"میانگین: {ocr_call_no_warmup_stats['avg']:.1f} ms | "
                f"P95: {ocr_call_no_warmup_stats['p95']:.1f} ms | "
                f"نرخ رد Regex: {report_data['ocr_diagnostics']['regex_rejection_rate_pct']}%"
            )
        if gpu_info["cuda_available"]:
            print(
                f"🖥️ GPU: {gpu_info['gpu_name']} | "
                f"Peak VRAM: {gpu_info['vram_peak_allocated_mb']} MB / {gpu_info['vram_total_mb']} MB"
            )
        if saved_json_path:
            print("-" * 78)
            print(f"📄 فایل گزارش v2 آماده ارسال (JSON): {os.path.abspath(saved_json_path)}")
            print(f"📈 فایل دیتای فریم‌به‌فریم (CSV):     {os.path.abspath(saved_csv_path)}")
        print("=" * 78)


if __name__ == "__main__":
    process_video_lpr(VIDEO_SOURCE, VIDEO_OUTPUT, YOLO_WEIGHTS)