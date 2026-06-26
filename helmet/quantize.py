from ultralytics import YOLO

# 加载训练好的最佳权重
model = YOLO("G:/projects/helmet/runs/train1-2/weights/best.pt")

# 导出INT8量化模型
model.export(
    format="onnx",
    imgsz=640,
    int8=True,
    data="G:/projects/helmet/data.yaml",
)

print("量化导出完成")