import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont
from ultralytics import YOLO
from hezar.models import Model


def normalize_text(text):
    if not text: return "بدون متن"
    normalization_map = {'۰': '0', '۱': '1', '۲': '2', '۳': '3', '۴': '4',
                         '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9', 'ي': 'ی', 'ك': 'ک'}
    for fa_char, en_char in normalization_map.items():
        text = text.replace(fa_char, en_char)
    return text.replace('ایران', '').replace(' ', '').strip()


class LPR_App:
    def __init__(self, root):
        self.root = root
        self.root.title("نرم‌افزار هوشمند تشخیص و خواندن پلاک")
        self.root.geometry("900x700")

        # بارگذاری مدل‌ها در زمان اجرای اولیه
        print("⏳ در حال بارگذاری مدل YOLO و Hezar... لطفا صبر کنید.")
        self.yolo_model = YOLO(r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\plate_detector_yolo26m-trained\weights\best.pt")
        self.ocr_model = Model.load("hezarai/crnn-fa-license-plate-recognition-v2")
        print("✅ مدل‌ها با موفقیت لود شدند!")

        self.image_paths = []
        self.current_index = 0

        # تنظیمات رابط کاربری
        self.btn_select = tk.Button(root, text="📂 انتخاب تصاویر", font=("Tahoma", 12, "bold"), bg="#4CAF50", fg="white",
                                    command=self.select_images)
        self.btn_select.pack(pady=10)

        self.lbl_result = tk.Label(root, text="پلاک: -", font=("Tahoma", 18, "bold"), fg="#D32F2F")
        self.lbl_result.pack(pady=5)

        self.canvas = tk.Canvas(root, width=800, height=500, bg="#E0E0E0")
        self.canvas.pack(pady=10)

        # دکمه‌های ناوبری
        frame_nav = tk.Frame(root)
        frame_nav.pack()

        self.btn_prev = tk.Button(frame_nav, text="◀ عکس قبلی", font=("Tahoma", 11), state=tk.DISABLED,
                                  command=self.show_prev)
        self.btn_prev.grid(row=0, column=0, padx=20)

        self.btn_next = tk.Button(frame_nav, text="عکس بعدی ▶", font=("Tahoma", 11), state=tk.DISABLED,
                                  command=self.show_next)
        self.btn_next.grid(row=0, column=1, padx=20)

    def select_images(self):
        paths = filedialog.askopenfilenames(title="انتخاب عکس‌های خودرو",
                                            filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
        if paths:
            self.image_paths = list(paths)
            self.current_index = 0
            self.update_ui()

    def update_ui(self):
        self.btn_prev.config(state=tk.NORMAL if self.current_index > 0 else tk.DISABLED)
        self.btn_next.config(state=tk.NORMAL if self.current_index < len(self.image_paths) - 1 else tk.DISABLED)
        self.process_and_display()

    def show_next(self):
        self.current_index += 1
        self.update_ui()

    def show_prev(self):
        self.current_index -= 1
        self.update_ui()

    def process_and_display(self):
        img_path = self.image_paths[self.current_index]
        img_bgr = cv2.imread(img_path)
        if img_bgr is None: return

        # فاز ۱: کادرکشی با YOLO
        results = self.yolo_model.predict(img_bgr, conf=0.6, verbose=False)
        final_text = "پلاکی یافت نشد"

        if results and len(results[0].boxes) > 0:
            box = results[0].boxes[0]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # بُرش پلاک و فاز ۲: خواندن با Hezar
            plate_crop = img_bgr[y1:y2, x1:x2]
            plate_pil = Image.fromarray(cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB))
            ocr_res = self.ocr_model.predict(plate_pil)

            if ocr_res:
                final_text = normalize_text(ocr_res[0]['text'])

            # رسم کادر سبز روی عکس اصلی
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # آماده‌سازی تصویر برای نمایش در نرم‌افزار
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)

        # تغییر سایز برای جا شدن در پنجره
        img_pil.thumbnail((800, 500), Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(img_pil)

        self.canvas.create_image(400, 250, image=self.tk_image)
        self.lbl_result.config(text=f"متن پلاک: {final_text}")


if __name__ == "__main__":
    root = tk.Tk()
    app = LPR_App(root)
    root.mainloop()