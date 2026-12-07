import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from hezar.models import Model


def normalize_text(text):
    if not text: return "بدون متن"
    normalization_map = {'۰': '0', '۱': '1', '۲': '2', '۳': '3', '۴': '4',
                         '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9', 'ي': 'ی', 'ك': 'ک'}
    for fa_char, en_char in normalization_map.items():
        text = text.replace(fa_char, en_char)
    return text.replace('ایران', '').replace(' ', '').strip()


def process_video_tracking(video_path, output_path, yolo_weights):
    print("⏳ در حال بارگذاری مدل YOLO و Hezar...")
    # لود کردن مدل YOLO آموزش دیده شما روی گرافیک
    yolo_model = YOLO(yolo_weights)
    # لود کردن مدل OCR هزار
    ocr_model = Model.load("hezarai/crnn-fa-license-plate-recognition-v2")
    print("✅ مدل‌ها با موفقیت لود شدند!\n" + "-" * 40)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ خطا در باز کردن ویدیو!")
        return

    # استخراج تنظیمات ویدیو برای ذخیره فایل خروجی
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # 🧠 دفترچه ثبت پلاک‌ها: {Track_ID: Text}
    processed_plates = {}

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # اجرای الگوریتم ByteTrack روی فریم فعلی
        results = yolo_model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)

        # اگر پلاکی پیدا شد و Track ID به آن اختصاص یافت
        if results and results[0].boxes and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = box
                plate_width = x2 - x1

                # 🛑 منطق ثبت یک‌باره: اگر این ID جدید است، آن را به OCR بفرست
                if track_id not in processed_plates:
                    # فیلتر ابعاد (یافته‌های فاز ۲): پلاک‌های کوچکتر از ۸۰ پیکسل پردازش نمی‌شوند
                    if plate_width >= 80:
                        plate_crop = frame[y1:y2, x1:x2]
                        # ارسال کراپ کاملاً خام و رنگی به هزار (بدون فیلترهای OpenCV)
                        plate_pil = Image.fromarray(cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB))
                        ocr_res = ocr_model.predict(plate_pil)
                        plate_text = normalize_text(ocr_res[0]['text']) if ocr_res else "ناخوانا"

                        # ذخیره در دفترچه برای فریم‌های بعدی
                        processed_plates[track_id] = plate_text
                    else:
                        # در فریم‌های بعدی که ماشین نزدیک‌تر شد پردازش می‌کنیم
                        continue

                # 🎨 رسم کادر و چاپ متن روی فریم
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                text_to_show = processed_plates.get(track_id, "درحال اسکن...")

                # چون OpenCV از حروف فارسی پشتیبانی نمی‌کند، از PIL استفاده می‌کنیم
                img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(img_pil)

                # اگر فونت فارسی (مثل Tahoma) روی سیستم دارید، مسیر آن را بدهید تا زیباتر شود
                # font = ImageFont.truetype("tahoma.ttf", 32)
                # draw.text((x1, y1 - 35), f"ID:{track_id} | {text_to_show}", font=font, fill=(0, 255, 0))

                draw.text((x1, y1 - 35), f"ID:{track_id} | {text_to_show}", fill=(0, 255, 0))
                frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        # ذخیره فریم در ویدیوی خروجی
        out.write(frame)

        # نمایش زنده (برای متوقف کردن دکمه q را بزنید)
        cv2.imshow("LPR Tracking", cv2.resize(frame, (1024, 768)))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\n🎬 پردازش ویدیو تمام شد! تعداد کل فریم‌ها: {frame_count}")
    print(f"📁 ویدیوی خروجی ذخیره شد: {output_path}")
    print("📊 پلاک‌های ثبت شده در سیستم:")
    for tid, txt in processed_plates.items():
        print(f"  - ماشین ID {tid}: {txt}")


if __name__ == '__main__':
    # ================= تنظیمات مسیرها =================
    # ۱. آدرس فایل best.pt خودتان را قرار دهید
    YOLO_WEIGHTS = r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\plate_detector_yolo26m-trained\weights\best.pt"

    # ۲. آدرس یک ویدیوی تستی از حرکت ماشین‌ها
    VIDEO_INPUT = r"آدرس_ویدیوی_ورودی.mp4"

    # ۳. آدرس ذخیره ویدیوی پردازش‌شده
    VIDEO_OUTPUT = r"output_tracked.mp4"
    # ==================================================

    process_video_tracking(VIDEO_INPUT, VIDEO_OUTPUT, YOLO_WEIGHTS)