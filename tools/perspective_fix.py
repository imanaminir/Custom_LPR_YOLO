import cv2
import numpy as np


def dual_heuristic_warp(image_path):
    # ۱. خواندن تصویر
    img = cv2.imread(image_path)
    if img is None:
        print("❌ تصویر پیدا نشد.")
        return

    h, w = img.shape[:2]
    print(f"📏 ابعاد تصویر ورودی: عرض {w} | ارتفاع {h}")

    # ۲. ریاضیات: محاسبه ارتفاع منطقی و مقدار شیب
    # فرض می‌کنیم عرض واقعی پلاک حدود ۴.۵ برابر ارتفاع آن است
    true_h = int(w / 4.5)
    offset = max(0, h - true_h)

    # ۳. ابعاد تصویر استاندارد و نهایی پلاک (۵۰۰ در ۱۰۰ پیکسل)
    dst_rect = np.array([
        [0, 0],
        [500 - 1, 0],
        [500 - 1, 100 - 1],
        [0, 100 - 1]
    ], dtype="float32")

    # ==========================================
    # ⬅️ حدس اول: پلاک به سمت راست متمایل است (چپِ آن بالاتر است)
    # ==========================================
    src_A = np.array([
        [0, 0],  # بالا-چپ
        [w, offset],  # بالا-راست
        [w, h],  # پایین-راست
        [0, h - offset]  # پایین-چپ
    ], dtype="float32")

    matrix_A = cv2.getPerspectiveTransform(src_A, dst_rect)
    warped_A = cv2.warpPerspective(img, matrix_A, (500, 100))

    # ==========================================
    # ➡️ حدس دوم: پلاک به سمت چپ متمایل است (راستِ آن بالاتر است)
    # ==========================================
    src_B = np.array([
        [0, offset],  # بالا-چپ
        [w, 0],  # بالا-راست
        [w, h - offset],  # پایین-راست
        [0, h]  # پایین-چپ
    ], dtype="float32")

    matrix_B = cv2.getPerspectiveTransform(src_B, dst_rect)
    warped_B = cv2.warpPerspective(img, matrix_B, (500, 100))

    # ۴. نمایش تصاویر در کنار هم
    # چون عکس ورودی مربعی است و خروجی‌ها مستطیل کشیده، برای نمایش بهتر تغییر سایز می‌دهیم
    img_resized = cv2.resize(img, (300, 300))

    cv2.imshow("1. Original Tilted Plate", img_resized)
    cv2.imshow("2. Hypothesis A (Left was higher)", warped_A)
    cv2.imshow("3. Hypothesis B (Right was higher)", warped_B)

    print("👀 پنجره‌های تصویر باز شدند. برای بستن آن‌ها یک کلید روی کیبورد فشار دهید.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# آدرس دقیق عکس day_00200.jpg را اینجا قرار بده
dual_heuristic_warp(
    r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\runs\detect\LPR_Results\Test_Inference\crops\license_plate\day_00200.jpg")