import os
import xml.etree.ElementTree as ET
import cv2

# آدرس دقیق پوشه عکس‌ها و XMLهای خود را اینجا وارد کنید
dataset_dir = 'dataset/validation'

CLASS_ID = 0
TARGET_NAME = 'کل ناحیه پلاک'

for filename in os.listdir(dataset_dir):
    if filename.endswith('.xml'):
        xml_path = os.path.join(dataset_dir, filename)
        base_name = os.path.splitext(filename)[0]
        img_path = os.path.join(dataset_dir, base_name + '.jpg')

        # بررسی وجود عکس هم‌نام
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue
        img_height, img_width = img.shape[:2]

        tree = ET.parse(xml_path)
        root = tree.getroot()

        yolo_lines = []
        for obj in root.findall('object'):
            name = obj.find('name').text

            # ما فقط تگ کل ناحیه پلاک را برای کراپ کردن نیاز داریم
            if name == TARGET_NAME:
                bndbox = obj.find('bndbox')
                xmin = float(bndbox.find('xmin').text)
                ymin = float(bndbox.find('ymin').text)
                xmax = float(bndbox.find('xmax').text)
                ymax = float(bndbox.find('ymax').text)

                # نرمال‌سازی مختصات برای YOLO (اعداد بین 0 و 1)
                x_center = ((xmin + xmax) / 2.0) / img_width
                y_center = ((ymin + ymax) / 2.0) / img_height
                box_width = (xmax - xmin) / img_width
                box_height = (ymax - ymin) / img_height

                # جلوگیری از خروج مختصات از کادر تصویر
                x_center, y_center = max(0, min(x_center, 1)), max(0, min(y_center, 1))
                box_width, box_height = max(0, min(box_width, 1)), max(0, min(box_height, 1))

                yolo_lines.append(f"{CLASS_ID} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")

        # ساخت فایل متنی در کنار عکس
        if yolo_lines:
            txt_path = os.path.join(dataset_dir, base_name + '.txt')
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(yolo_lines))

print("عملیات تبدیل فایل‌ها با موفقیت به پایان رسید!")