from ultralytics import YOLO
import glob
import random
import os

if __name__ == '__main__':
    model = YOLO("G:/projects/helmet_v2/runs/train1-2/weights/best.pt")
    
    # 从测试集随机选10张图
    all_images = glob.glob("G:/projects/helmet_v2/test/images/*.jpg")
    selected = random.sample(all_images, min(10, len(all_images)))
    
    # 输出目录
    output_dir = "G:/projects/assets/detections"
    os.makedirs(output_dir, exist_ok=True)
    
    results = model(
        selected,
        save=True,
        project="G:/projects/assets",
        name="detections",
        exist_ok=True,
        conf=0.25
    )
    
    print(f"检测完成，结果保存在 G:/projects/assets/detections")
    for i, r in enumerate(results):
        print(f"图{i+1}: 检测到{len(r.boxes)}个目标")