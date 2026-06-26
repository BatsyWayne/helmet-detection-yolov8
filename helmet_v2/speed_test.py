import onnxruntime as ort
import numpy as np
import time

def benchmark_onnx(model_path, providers, n_runs=200):
    sess = ort.InferenceSession(model_path, providers=providers)
    input_name = sess.get_inputs()[0].name
    dummy = np.random.randn(1, 3, 640, 640).astype(np.float32)

    # 预热
    for _ in range(10):
        sess.run(None, {input_name: dummy})

    # 计时
    start = time.perf_counter()
    for _ in range(n_runs):
        sess.run(None, {input_name: dummy})
    return (time.perf_counter() - start) / n_runs * 1000

if __name__ == '__main__':
    fp32 = "G:/projects/helmet_v2/runs/train1-2/weights/best.onnx"
    int8 = "G:/projects/helmet_v2/runs/train1-2/weights/best_int8_v2.onnx"

    cpu = ['CPUExecutionProvider']
    gpu = ['CUDAExecutionProvider', 'CPUExecutionProvider']

    print("CPU FP32...")
    t = benchmark_onnx(fp32, cpu)
    print(f"CPU FP32: {t:.2f}ms")

    print("CPU INT8...")
    t = benchmark_onnx(int8, cpu)
    print(f"CPU INT8: {t:.2f}ms")

    print("GPU FP32...")
    t = benchmark_onnx(fp32, gpu)
    print(f"GPU FP32: {t:.2f}ms")

    print("GPU INT8...")
    t = benchmark_onnx(int8, gpu)
    print(f"GPU INT8: {t:.2f}ms")