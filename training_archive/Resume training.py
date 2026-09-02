from ultralytics import YOLO

def resume_plate_detector():
    # بارگذاری آخرین وضعیتی که امروز ذخیره شد
    model = YOLO(r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\runs\detect\models\plate_detector_yolo26m-8\weights\last.pt")

    print("🚀 Resuming optimized YOLO26m training process...")

    # فقط با فعال کردن resume=True خودش بقیه تنظیمات را از دور قبل می‌خواند
    results = model.train(resume=True)

if __name__ == '__main__':
    resume_plate_detector()