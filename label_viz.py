import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path
from collections import Counter

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

names = ['helmet_blue', 'helmet_white', 'helmet_yellow', 'no_hard_hat']
colors = ['#4C9BE8', '#F0F0F0', '#F5C518', '#E85C4C']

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

v1 = count_labels("G:/projects/helmet")
v2 = count_labels("G:/projects/helmet_v2")

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle('Label Distribution: V1 vs V2', fontsize=16, fontweight='bold')

for row, (version, data, label) in enumerate([
    (v1, v1, 'V1 (Original - Biased Split)'),
    (v2, v2, 'V2 (Fixed - Random Split)')
]):
    for col, split in enumerate(['train', 'valid', 'test']):
        ax = axes[row][col]
        counter = data.get(split, Counter())
        total = sum(counter.values())
        counts = [counter.get(i, 0) for i in range(4)]
        pcts = [c / total * 100 if total > 0 else 0 for c in counts]

        bars = ax.bar(names, counts, color=colors, edgecolor='gray', linewidth=0.5)

        for bar, pct in zip(bars, pcts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + total*0.01,
                    f'{pct:.1f}%', ha='center', va='bottom', fontsize=8)

        ax.set_title(f'{label}\n{split} set (total: {total})', fontsize=9)
        ax.set_ylabel('Count')
        ax.set_xticklabels(['blue', 'white', 'yellow', 'no_hat'], fontsize=8)
        ax.set_ylim(0, max(counts) * 1.2 if max(counts) > 0 else 1)
        ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('G:/projects/label_distribution.png', dpi=150, bbox_inches='tight')
print("保存到 G:/projects/label_distribution.png")
plt.show()