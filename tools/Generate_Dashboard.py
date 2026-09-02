import pandas as pd
import os


def create_interactive_dashboard():
    csv_file = "OCR_Error_Log_Categorized.csv"
    # مسیر عکس‌ها را چک کن تا دقیقاً مسیر سیستم خودت باشد
    images_folder = r"C:\Users\AIA-I\PycharmProjects\Custom_LPR_YOLO\runs\detect\LPR_Results\Test_Inference\crops\license_plate"
    output_html = "Interactive_Error_Dashboard.html"

    if not os.path.exists(csv_file):
        print("❌ فایل CSV لاگ پیدا نشد!")
        return

    df = pd.read_csv(csv_file)
    target_categories = ["Medium (80 - 120px)", "Large (> 120px)"]
    df_filtered = df[df['دسته‌بندی مقیاس'].isin(target_categories)]

    # بخش اول: هدر HTML، کدهای CSS و جاوا اسکریپت
    html_head = """
    <html>
    <head>
        <meta charset="utf-8">
        <title>داشبورد تعاملی تحلیل خطای OCR</title>
        <style>
            body { font-family: Tahoma, Arial; background-color: #f4f4f9; direction: rtl; padding: 20px; margin-top: 80px;}
            .header-panel { position: fixed; top: 0; left: 0; right: 0; background: #343a40; color: white; padding: 15px 20px; display: flex; justify-content: space-between; align-items: center; z-index: 1000; box-shadow: 0 2px 10px rgba(0,0,0,0.2);}
            .control-group { display: flex; gap: 10px; align-items: center; }
            input[type="text"] { padding: 8px; border-radius: 4px; border: none; outline: none; }
            button { padding: 8px 15px; border: none; border-radius: 4px; cursor: pointer; font-family: Tahoma; font-weight: bold;}
            .btn-add { background: #28a745; color: white; }
            .btn-export { background: #ffc107; color: #333; }
            .card { background: white; border-radius: 8px; padding: 15px; margin-bottom: 20px; box-shadow: 0 4px 8px rgba(0,0,0,0.1); display: flex; align-items: center; }
            .img-container { flex: 0 0 300px; text-align: center; margin-left: 20px; }
            img { max-width: 100%; height: auto; border: 2px solid #ddd; border-radius: 4px; }
            .info-container { flex: 1; font-size: 15px; line-height: 1.5; }
            .tag-btn { margin: 5px; padding: 6px 12px; background: #e9ecef; border: 1px solid #ccc; color: #333; transition: 0.2s; }
            .tag-btn:hover { background: #ced4da; }
            .tag-btn.selected { background: #007bff; color: white; border-color: #0056b3; }
            .tags-container { margin-top: 15px; padding-top: 10px; border-top: 1px dashed #ccc; }
        </style>
        <script>
            // دسته‌های پیش‌فرض
            let categories = ['سایه خشن', 'پیچ روی پلاک', 'تاری/پیکسلی', 'کثیفی/گل‌ولای', 'زاویه تند (کج)'];
            let annotations = {}; // ذخیره انتخاب‌ها: filename -> category

            function renderButtons() {
                document.querySelectorAll('.tags-container').forEach(container => {
                    let filename = container.getAttribute('data-filename');
                    container.innerHTML = '<b>نوع ایراد تصویر: </b><br>';
                    categories.forEach(cat => {
                        let btn = document.createElement('button');
                        btn.innerText = cat;
                        btn.className = 'tag-btn ' + (annotations[filename] === cat ? 'selected' : '');
                        btn.onclick = () => {
                            // اگر قبلا انتخاب شده بود، انتخابش رو بردار (Toggle)
                            annotations[filename] = annotations[filename] === cat ? '' : cat;
                            renderButtons(); 
                        };
                        container.appendChild(btn);
                    });
                });
            }

            function addCategory() {
                let input = document.getElementById('new-cat-input');
                let newCat = input.value.trim();
                if(newCat && !categories.includes(newCat)) {
                    categories.push(newCat);
                    input.value = '';
                    renderButtons();
                }
            }

            function exportCSV() {
                // اضافه کردن کاراکتر BOM برای پشتیبانی از فارسی در اکسل
                let csvContent = "data:text/csv;charset=utf-8,\\uFEFFنام فایل,ایراد ثبت شده\\n";
                for (let file in annotations) {
                    if (annotations[file]) {
                        csvContent += file + "," + annotations[file] + "\\n";
                    }
                }
                let encodedUri = encodeURI(csvContent);
                let link = document.createElement("a");
                link.setAttribute("href", encodedUri);
                link.setAttribute("download", "Manual_Annotations.csv");
                document.body.appendChild(link);
                link.click();
                document.body.removeChild(link);
            }

            window.onload = renderButtons;
        </script>
    </head>
    <body>
        <div class="header-panel">
            <div>
                <h2>🔍 داشبورد تحلیل و برچسب‌گذاری خطاها</h2>
            </div>
            <div class="control-group">
                <input type="text" id="new-cat-input" placeholder="دسته‌بندی جدید...">
                <button class="btn-add" onclick="addCategory()">+ افزودن دسته</button>
                <button class="btn-export" onclick="exportCSV()">💾 دانلود فایل اکسل برچسب‌ها</button>
            </div>
        </div>
    """

    # بخش دوم: تولید کارت‌ها برای هر عکس
    html_cards = ""
    for index, row in df_filtered.iterrows():
        img_name = row['نام فایل']
        category = row['دسته‌بندی مقیاس']
        true_text = row['متن واقعی (XML)']
        pred_text = row['تشخیص مدل']
        errors = row['جزئیات جابه‌جایی']

        img_path = os.path.join(images_folder, img_name)
        img_url = "file:///" + img_path.replace("\\", "/")

        html_cards += f"""
        <div class="card">
            <div class="img-container">
                <img src="{img_url}" alt="{img_name}">
                <p style="font-size: 12px; color: #777;">{img_name}</p>
            </div>
            <div class="info-container">
                <span style="background:#d4edda; padding:4px 8px; border-radius:4px;">{category}</span>
                <p>✅ <b>متن واقعی:</b> {true_text}</p>
                <p>❌ <b>تشخیص مدل:</b> {pred_text}</p>
                <p style="color:#dc3545; font-weight:bold;">⚠️ اشتباهات: {errors}</p>
                <!-- ظرف دکمه‌های جاوا اسکریپت -->
                <div class="tags-container" data-filename="{img_name}"></div>
            </div>
        </div>
        """

    html_tail = "</body></html>"

    # ترکیب همه بخش‌ها و ذخیره فایل
    final_html = html_head + html_cards + html_tail
    with open(output_html, "w", encoding="utf-8-sig") as f:
        f.write(final_html)

    print(f"🎉 داشبورد تعاملی با موفقیت ساخته شد! فایل {output_html} را در مرورگر باز کنید.")


if __name__ == "__main__":
    create_interactive_dashboard()