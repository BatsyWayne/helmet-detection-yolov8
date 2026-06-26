from ultralytics import YOLO
import onnxruntime
from onnxruntime.quantization import quantize_dynamic, QuantType
import os

if __name__ == '__main__':
    # 第一步：导出FP32 ONNX
    print("导出FP32 ONNX模型...")
    model = YOLO("G:/projects/helmet/runs/train1-2/weights/best.pt")
    model.export(format="onnx", imgsz=640, simplify=True)
    
    fp32_path = "G:/projects/helmet/runs/train1-2/weights/best.onnx"
    int8_path = "G:/projects/helmet/runs/train1-2/weights/best_int8_v2.onnx"
    
    # 第二步：动态量化
    print("执行INT8动态量化...")
    quantize_dynamic(
        fp32_path,
        int8_path,
        weight_type=QuantType.QInt8
    )
    
    fp32_size = os.path.getsize(fp32_path) / 1024 / 1024
    int8_size = os.path.getsize(int8_path) / 1024 / 1024
    print(f"FP32模型大小: {fp32_size:.1f}MB")
    print(f"INT8模型大小: {int8_size:.1f}MB")
    print(f"压缩比: {fp32_size/int8_size:.1f}x")
    print("量化完成")