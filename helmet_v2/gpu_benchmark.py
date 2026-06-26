from ultralytics import YOLO
import time

def benchmark_trt(model_path, n_runs=200):
    model = YOLO(model_path)
    dummy_path = "G:/projects/helmet_v2/test/images"
    
    import glob
    imgs = glob.glob(dummy_path + "/*.jpg")[:1]
    
    # 预热
    for _ in range(10):
        model(imgs[0], verbose=False)
    
    # 计时
    start = time.perf_counter()
    for _ in range(n_runs):
        model(imgs[0], verbose=False)
    elapsed = (time.perf_counter() - start) / n_runs * 1000
    return elapsed

if __name__ == '__main__':
    print("GPU FP32 PyTorch...")
    t_fp32 = benchmark_trt("G:/projects/helmet_v2/runs/train1-2/weights/best.pt")
    print(f"GPU FP32: {t_fp32:.2f}ms")

    print("GPU FP16 TensorRT...")
    t_fp16 = benchmark_trt("G:/projects/helmet_v2/runs/train1-2/weights/best.engine")
    print(f"GPU FP16: {t_fp16:.2f}ms")

    print(f"\nFP16 vs FP32 速度提升: {t_fp32/t_fp16:.2f}x")