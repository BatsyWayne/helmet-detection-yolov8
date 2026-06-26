from ultralytics import YOLO

def main():
    # FP32原始模型
    print("=" * 40)
    print("测试FP32模型")
    model_fp32 = YOLO("G:/projects/helmet_v2/runs/train1-2/weights/best.pt")
    results_fp32 = model_fp32.val(
        data="G:/projects/helmet_v2/data.yaml",
        imgsz=640,
        verbose=False,
        workers=0,
        device="cpu"
    )
    map50_fp32 = results_fp32.box.map50
    speed_fp32 = results_fp32.speed["inference"]
    print(f"FP32 mAP50: {map50_fp32:.4f}")
    print(f"FP32 推理速度: {speed_fp32:.2f}ms/image")

    # INT8量化模型
    print("=" * 40)
    print("测试INT8模型")
    model_int8 = YOLO("G:/projects/helmet_v2/runs/train1-2/weights/best_int8_v2.onnx")
    results_int8 = model_int8.val(
        data="G:/projects/helmet_v2/data.yaml",
        imgsz=640,
        verbose=False,
        workers=0,
        device="cpu"
    )
    map50_int8 = results_int8.box.map50
    speed_int8 = results_int8.speed["inference"]
    print(f"INT8 mAP50: {map50_int8:.4f}")
    print(f"INT8 推理速度: {speed_int8:.2f}ms/image")

    # 对比结果
    print("=" * 40)
    print("对比结果")
    fp32_size = 11.7
    int8_size = 3.2
    print(f"模型体积: {fp32_size}MB -> {int8_size}MB，压缩{fp32_size/int8_size:.1f}x")
    print(f"推理速度比值: {speed_fp32/speed_int8:.2f}x")
    print(f"mAP50损失: {(map50_fp32 - map50_int8)*100:.2f}%")

if __name__ == '__main__':
    main()