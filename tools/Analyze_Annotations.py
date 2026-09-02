import pandas as pd
import matplotlib.pyplot as plt

# خواندن فایل برچسب‌های دستی
try:
    df = pd.read_csv('Manual_Annotations (1).csv')

    # شمارش تعداد هر ایراد
    error_counts = df.iloc[:, 1].value_counts()

    # رسم نمودار
    plt.figure(figsize=(10, 6))
    error_counts.plot(kind='barh', color='crimson')
    plt.title('توزیع خطاهای ناعادلانه در سیستم OCR', fontsize=14, fontname='Tahoma')
    plt.xlabel('تعداد تکرار', fontsize=12, fontname='Tahoma')
    plt.ylabel('نوع ایراد', fontsize=12, fontname='Tahoma')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()

    plt.show()

    print("📊 خلاصه‌ی آماری:")
    print(error_counts)

except Exception as e:
    print("خطا در خواندن فایل:", e)