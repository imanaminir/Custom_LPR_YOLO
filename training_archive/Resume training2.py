from ultralytics import YOLO
import os


def resume_plate_detector():
    # پیدا کردن آدرس پوشه فعلی پروژه به صورت پویا
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # آدرس فایل last.pt در سیستم جدید
    weights_path = os.path.join(base_dir, "runs", "detect", "models", "plate_detector_yolo26m-8", "weights", "last.pt")

    # آدرس پوشه ذخیره‌سازی نتایج جدید
    project_dir = os.path.join(base_dir, "runs", "detect", "models")

    model = YOLO(weights_path)

    print("🚀 Resuming optimized YOLO26m training process...")

    # بازنویسی مسیر پروژه تا با سیستم جدید جایگزین شود
    results = model.train(
        resume=True,
        project=project_dir,
        name="plate_detector_yolo26m-8",
        exist_ok=True
    )


if __name__ == '__main__':
    resume_plate_detector()
