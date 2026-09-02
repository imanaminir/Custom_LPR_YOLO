import os
import cv2
import numpy as np
import xml.etree.ElementTree as ET
from hezar.models import Model
from PIL import Image
import jellyfish
import re


def normalize_text(text):
    if not text: return ""
    normalization_map = {
        '۰': '0', '۱': '1', '۲': '2', '۳': '3', '۴': '4',
        '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9',
        'ي': 'ی', 'ك': 'ک', ' ': '', 'ایران': '',
        '\u200c': '', '\u200d': ''
    }
    for fa_char, en_char in normalization_map.items():
        text = text.replace(fa_char, en_char)
    return text.strip()


def get_ground_truths_from_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    plates_bboxes, chars = [], []

    for obj in root.findall('object'):
        name = obj.find('name').text.strip()
        xmin = int(float(obj.find('bndbox/xmin').text))
        ymin = int(float(obj.find('bndbox/ymin').text))
        xmax = int(float(obj.find('bndbox/xmax').text))
        ymax = int(float(obj.find('bndbox/ymax').text))

        if name == 'کل ناحیه پلاک':
            plates_bboxes.append((xmin, ymin, xmax, ymax))
        else:
            cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
            chars.append({'name': name, 'x': xmin, 'cx': cx, 'cy': cy})

    ground_truths = []
    if not plates_bboxes:
        chars.sort(key=lambda c: c['x'])
        gt_text = "".join([c['name'] for c in chars])
        if gt_text: ground_truths.append(normalize_text(gt_text))
        return ground_truths

    for px_min, py_min, px_max, py_max in plates_bboxes:
        plate_chars = []
        for c in chars:
            if px_min <= c['cx'] <= px_max and py_min <= c['cy'] <= py_max:
                plate_chars.append(c)
        plate_chars.sort(key=lambda c: c['x'])
        gt_text = "".join([c['name'] for c in plate_chars])
        if gt_text: ground_truths.append(normalize_text(gt_text))

    return ground_truths


def is_valid_plate(text):
    """
    قاضی خودکار: بررسی می‌کند آیا متن فرمت پلاک ایران را دارد یا خیر
    (۲ عدد، ۱ کاراکتر غیر عددی، ۵ عدد) -> مجموعاً ۸ کاراکتر
    """
    return bool(re.match(r'^\d{2}[^\d]\d{5}$', text))


def smart_ocr_predict(image_path, model):
    """
    موتور استنتاج هوشمند همراه با مبدل هندسی
    """
    img = cv2.imread(image_path)
    if img is None: return ""

    h, w = img.shape[:2]

    # ۱. اگر پلاک افقی و کشیده است، نیازی به مبدل ندارد
    if h == 0 or (w / h) >= 3.0:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        texts = model.predict(Image.fromarray(img_rgb))
        return normalize_text(texts[0]['text']) if texts else ""

    # ۲. پلاک کج و مربعی است: فعال‌سازی مبدل هندسی دوگانه
    true_h = int(w / 4.5)
    offset = max(0, h - true_h)
    dst_rect = np.array([[0, 0], [500, 0], [500, 100], [0, 100]], dtype="float32")

    # ساخت حدس A (متمایل به راست)
    src_A = np.array([[0, 0], [w, offset], [w, h], [0, h - offset]], dtype="float32")
    warp_A = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src_A, dst_rect), (500, 100))

    # ساخت حدس B (متمایل به چپ)
    src_B = np.array([[0, offset], [w, 0], [w, h - offset], [0, h]], dtype="float32")
    warp_B = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src_B, dst_rect), (500, 100))

    # تبدیل به PIL و ارسال به مدل Hezar
    warp_A_rgb = Image.fromarray(cv2.cvtColor(warp_A, cv2.COLOR_BGR2RGB))
    warp_B_rgb = Image.fromarray(cv2.cvtColor(warp_B, cv2.COLOR_BGR2RGB))

    res_A = model.predict(warp_A_rgb)
    res_B = model.predict(warp_B_rgb)

    pred_A = normalize_text(res_A[0]['text']) if res_A else ""
    pred_B = normalize_text(res_B[0]['text']) if res_B else ""

    # ۳. قضاوت نهایی (Regex Validator)
    valid_A = is_valid_plate(pred_A)
    valid_B = is_valid_plate(pred_B)

    if valid_A and not valid_B: return pred_A
    if valid_B and not valid_A: return pred_B

    # اگر قاضی نتوانست تصمیم قطعی بگیرد، حدسی که طولش به ۸ نزدیک‌تر است را برگردان
    return pred_A if abs(len(pred_A) - 8) <= abs(len(pred_B) - 8) else pred_B


def evaluate_smart_pipeline():
    # مسیرها (مطابق سیستم خودت چک کن)
    crops_folder = r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\runs\detect\LPR_Results\Test_Inference\crops\license_plate"
    xml_folder = r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\datasets\IR-LPR\labels\test"

    print("⏳ بارگذاری مدل OCR...")
    model = Model.load("hezarai/crnn-fa-license-plate-recognition-v2")
    print("✅ مدل بارگذاری شد! در حال ارزیابی با مبدل هندسی هوشمند...\n" + "-" * 50)

    stats = {
        "Small (< 80px)": {"count": 0, "correct": 0, "chars": 0, "errors": 0},
        "Medium (80 - 120px)": {"count": 0, "correct": 0, "chars": 0, "errors": 0},
        "Large (> 120px)": {"count": 0, "correct": 0, "chars": 0, "errors": 0}
    }

    xml_cache = {}

    for filename in os.listdir(crops_folder):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')): continue

        image_path = os.path.join(crops_folder, filename)

        with Image.open(image_path) as temp_img:
            w, _ = temp_img.size

        if w < 80:
            category = "Small (< 80px)"
        elif 80 <= w <= 120:
            category = "Medium (80 - 120px)"
        else:
            category = "Large (> 120px)"

        base_name = os.path.splitext(filename)[0]
        clean_xml_name = base_name.split('-')[0].split('(')[0].strip()
        xml_path = os.path.join(xml_folder, f"{clean_xml_name}.xml")

        if not os.path.exists(xml_path): continue

        if clean_xml_name not in xml_cache:
            xml_cache[clean_xml_name] = get_ground_truths_from_xml(xml_path)
        possible_gts = xml_cache[clean_xml_name]
        if not possible_gts: continue

        # استفاده از موتور هوشمند جدید به جای پیش‌بینی مستقیم
        prediction = smart_ocr_predict(image_path, model)

        best_gt = min(possible_gts, key=lambda gt: jellyfish.levenshtein_distance(prediction, gt))
        distance = jellyfish.levenshtein_distance(prediction, best_gt)

        stats[category]["count"] += 1
        stats[category]["chars"] += len(best_gt)
        stats[category]["errors"] += distance
        if distance == 0:
            stats[category]["correct"] += 1

    print("\n📊" + "=" * 15 + " کارنامه نهایی با مبدل هندسی (Perspective Fix) " + "=" * 15)
    for cat, data in stats.items():
        if data["count"] > 0:
            acc = (data["correct"] / data["count"]) * 100
            cer = (data["errors"] / data["chars"]) * 100 if data["chars"] > 0 else 0
            print(f"📐 مقیاس: {cat}")
            print(f"   - تعداد پلاک‌ها: {data['count']}")
            print(f"   - 🎯 دقت رشته‌ای:  {acc:.2f}%")
            print(f"   - 🔤 نرخ خطای کاراکتر (CER): {cer:.2f}%")
            print("-" * 50)


if __name__ == '__main__':
    evaluate_smart_pipeline()