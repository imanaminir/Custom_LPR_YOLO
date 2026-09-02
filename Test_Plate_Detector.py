from ultralytics import YOLO
import os

# ۱. بارگذاری بهترین مدل (مغز متفکر) از پوشه آموزش
# مسیر فایل best.pt را دقیقاً اینجا قرار بده
model = YOLO(r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\plate_detector_yolo26m-trained\weights\best.pt")

# ۲. مسیر پوشه test در دیتاست شما
test_images_dir = r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\datasets\IR-LPR\images\test"

# ۳. اجرای عملیات استنتاج (پیش‌بینی) روی تمام عکس‌های پوشه تست
print("🔍 Scanning test images...")
results = model.predict(
    source=test_images_dir,
    conf=0.6,          # فقط پلاک‌هایی که بالای 60 درصد مطمئن است را قبول کند
    save=True,         # عکس‌های خروجی همراه با کادر کشیده شده ذخیره شوند
    save_crop=True,    # 🎯 این مهم‌ترین دستور است: پلاک‌ها را برای فاز OCR بُرش بزن و ذخیره کن!
    project="LPR_Results",
    name="Test_Inference",
    exist_ok=True
)

print("✅ Processing complete! Check the 'LPR_Results/Test_Inference' folder.")