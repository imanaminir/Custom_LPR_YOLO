import os
import yaml


def create_project_structure():
    # لیست پوشه‌های استاندارد برای YOLO
    directories = [
        "datasets/IR-LPR/images/train",
        "datasets/IR-LPR/images/val",
        "datasets/IR-LPR/labels/train",
        "datasets/IR-LPR/labels/val",
        "models"
    ]

    # ساخت پوشه‌ها
    print("--- Creating Directories ---")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created: {directory}")

    # محتوای فایل تنظیمات دیتاست (dataset.yaml)
    yaml_content = {
        'path': './datasets/IR-LPR',
        'train': 'images/train',
        'val': 'images/val',
        'names': {0: 'license_plate'}
    }

    # ساخت فایل dataset.yaml
    print("\n--- Creating Files ---")
    with open('dataset.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
    print("✅ Created: dataset.yaml")

    # ساخت فایل خالی برای کد آموزش مدل
    with open('train_yolo.py', 'w', encoding='utf-8') as f:
        f.write("# Training script will be written here...\n")
    print("✅ Created: train_yolo.py")

    print("\n🎉 Project structure created successfully! 🎉")


if __name__ == "__main__":
    create_project_structure()