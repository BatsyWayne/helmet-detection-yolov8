from ultralytics import YOLO
import cv2
import glob

if __name__ == '__main__':
    model = YOLO("G:/projects/helmet/runs/train1-2/weights/best_int8.onnx", task="detect")
    
    # 找一张测试图片
    imgs = glob.glob("G:/projects/helmet/valid/images/*.jpg")
    img = imgs[0]
    print(f"测试图片: {img}")
    
    results = model(img, device="cpu")
    print(f"检测到的框数量: {len(results[0].boxes)}")
    print(f"置信度: {results[0].boxes.conf if len(results[0].boxes) > 0 else '无'}")