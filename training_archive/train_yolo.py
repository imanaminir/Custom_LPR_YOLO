import os
import xml.etree.ElementTree as ET
from hezar.models import Model
from PIL import Image
import jellyfish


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


def evaluate_scale_sensitivity():
    crops_folder = r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\runs\detect\LPR_Results\Test_Inference\crops\license_plate"
    xml_folder = r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\datasets\IR-LPR\labels\test"

    print("⏳ بارگذاری مدل OCR...")
    model = Model.load("hezarai/crnn-fa-license-plate-recognition-v2")
    print("✅ مدل بارگذاری شد!\n" + "-" * 50)

    # دیکشنری آمار برای ۳ مقیاس مختلف
    stats = {
        "Small (< 80px)": {"count": 0, "correct": 0, "chars": 0, "errors": 0},
        "Medium (80 - 120px)": {"count": 0, "correct": 0, "chars": 0, "errors": 0},
        "Large (> 120px)": {"count": 0, "correct": 0, "chars": 0, "errors": 0}
    }

    xml_cache = {}

    for filename in os.listdir(crops_folder):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')): continue

        image_path = os.path.join(crops_folder, filename)
        image = Image.open(image_path)
        w, h = image.size

        # دسته‌بندی بر اساس عرض پلاک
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

        texts = model.predict(image)
        prediction = normalize_text(texts[0]['text']) if texts else ""

        best_gt = min(possible_gts, key=lambda gt: jellyfish.levenshtein_distance(prediction, gt))
        distance = jellyfish.levenshtein_distance(prediction, best_gt)

        # ثبت آمار در دسته مربوطه
        stats[category]["count"] += 1
        stats[category]["chars"] += len(best_gt)
        stats[category]["errors"] += distance
        if distance == 0:
            stats[category]["correct"] += 1

    # چاپ گزارش نهایی
    print("\n📊" + "=" * 15 + " تحلیل حساسیت به مقیاس (بدون پیش‌پردازش) " + "=" * 15)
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
    evaluate_scale_sensitivity()