import os
import random
import shutil
from pathlib import Path

# 收集所有图片
all_images = []
for split in ['train', 'valid', 'test']:
    img_dir = Path(f"G:/projects/helmet/{split}/images")
    all_images.extend(list(img_dir.glob("*.jpg")))

# 打乱
random.shuffle(all_images)

# 按比例分配
n = len(all_images)
train_end = int(n * 0.7)
valid_end = int(n * 0.9)

splits = {
    'train': all_images[:train_end],
    'valid': all_images[train_end:valid_end],
    'test': all_images[valid_end:]
}

# 先清空目标文件夹，再移动
for split, images in splits.items():
    img_out = Path(f"G:/projects/helmet_v2/{split}/images")
    lbl_out = Path(f"G:/projects/helmet_v2/{split}/labels")
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    
    for img_path in images:
        # 移动图片
        shutil.copy(img_path, img_out / img_path.name)
        # 移动对应label
        lbl_path = img_path.parent.parent / "labels" / img_path.with_suffix('.txt').name
        if lbl_path.exists():
            shutil.copy(lbl_path, lbl_out / lbl_path.name)

print("完成")