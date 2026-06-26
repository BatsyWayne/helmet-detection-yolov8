import os
from pathlib import Path
from collections import Counter

names = ['helmet_blue', 'helmet_white', 'helmet_yellow', 'no_hard_hat']

def count_labels(dataset_path):
    dataset_path = Path(dataset_path)
    results = {}
    for split in ['train', 'valid', 'test']:
        label_dir = dataset_path / split / 'labels'
        if not label_dir.exists():
            continue
        counter = Counter()
        for txt_file in label_dir.glob('*.txt'):
            with open(txt_file) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        cls_id = int(line.split()[0])
                        counter[cls_id] += 1
        results[split] = counter
    return results

print("=" * 50)
print("V1数据集标注分布")
print("=" * 50)
v1 = count_labels("G:/projects/helmet")
for split, counter in v1.items():
    total = sum(counter.values())
    print(f"\n{split}集 (共{total}个标注):")
    for i, name in enumerate(names):
        count = counter.get(i, 0)
        pct = count / total * 100 if total > 0 else 0
        print(f"  {name}: {count} ({pct:.1f}%)")

print("\n" + "=" * 50)
print("V2数据集标注分布")
print("=" * 50)
v2 = count_labels("G:/projects/helmet_v2")
for split, counter in v2.items():
    total = sum(counter.values())
    print(f"\n{split}集 (共{total}个标注):")
    for i, name in enumerate(names):
        count = counter.get(i, 0)
        pct = count / total * 100 if total > 0 else 0
        print(f"  {name}: {count} ({pct:.1f}%)")