import base64
import io
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from PIL import Image

# ── 配置 ──────────────────────────────────────────────────────────────────────
MODEL_PATH = Path(__file__).parent / "best.onnx"
CLASS_NAMES = ["helmet_blue", "helmet_white", "helmet_yellow", "no_hard_hat"]
COLORS = {
    "helmet_blue":   (0, 255, 0),      # 绿色，蓝色背景上最醒目
    "helmet_white":  (0, 165, 255),    # 橙色，白色背景上醒目
    "helmet_yellow": (255, 0, 255),    # 洋红，黄色背景上醒目
    "no_hard_hat":   (0, 0, 255),      # 红色，警示色
}
INPUT_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD  = 0.45

# ── 模型加载（启动时只加载一次）────────────────────────────────────────────────
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"模型文件不存在: {MODEL_PATH}")

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)
input_name  = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
print(f"模型加载完成: {MODEL_PATH.name}")

# ── FastAPI 应用 ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Helmet Detection API",
    description="YOLOv8 工业安全帽检测推理服务（ONNX FP32，CPU）",
    version="1.0.0",
)


# ── 工具函数 ───────────────────────────────────────────────────────────────────
def preprocess(img_bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """letterbox缩放到640x640，返回(blob, scale, pad_x, pad_y)"""
    h, w = img_bgr.shape[:2]
    scale = INPUT_SIZE / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(img_bgr, (new_w, new_h))

    pad_x = (INPUT_SIZE - new_w) // 2
    pad_y = (INPUT_SIZE - new_h) // 2
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    blob = canvas[:, :, ::-1].astype(np.float32) / 255.0   # BGR→RGB, 归一化
    blob = blob.transpose(2, 0, 1)[np.newaxis]              # HWC→NCHW
    return blob, scale, pad_x, pad_y


def nms(boxes, scores, iou_thr):
    """简单NMS，返回保留的索引"""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thr]
    return keep


def postprocess(output: np.ndarray, scale: float, pad_x: int, pad_y: int,
                orig_h: int, orig_w: int) -> list[dict]:
    """
    output shape: (1, 8, 8400) —— YOLOv8 ONNX 标准输出
    8 = 4(xywh) + 4(类别得分)
    """
    preds = output[0].T           # (8400, 8)
    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]   # (8400, 4)

    conf = class_scores.max(axis=1)
    mask = conf >= CONF_THRESHOLD
    if not mask.any():
        return []

    boxes_xywh  = boxes_xywh[mask]
    class_scores = class_scores[mask]
    conf         = conf[mask]
    cls_ids      = class_scores.argmax(axis=1)

    # xywh（在640×640 letterbox空间）→ xyxy（原图空间）
    cx, cy, bw, bh = boxes_xywh.T
    x1 = (cx - bw / 2 - pad_x) / scale
    y1 = (cy - bh / 2 - pad_y) / scale
    x2 = (cx + bw / 2 - pad_x) / scale
    y2 = (cy + bh / 2 - pad_y) / scale
    x1 = np.clip(x1, 0, orig_w)
    y1 = np.clip(y1, 0, orig_h)
    x2 = np.clip(x2, 0, orig_w)
    y2 = np.clip(y2, 0, orig_h)
    xyxy = np.stack([x1, y1, x2, y2], axis=1)

    # 按类别分别做NMS
    detections = []
    for cls_id in np.unique(cls_ids):
        idx = np.where(cls_ids == cls_id)[0]
        keep = nms(xyxy[idx], conf[idx], IOU_THRESHOLD)
        for k in keep:
            i = idx[k]
            detections.append({
                "class_id":   int(cls_id),
                "class_name": CLASS_NAMES[int(cls_id)],
                "confidence": float(round(float(conf[i]), 4)),
                "bbox":       [float(round(v, 1)) for v in xyxy[i].tolist()],
                # bbox格式: [x1, y1, x2, y2]，像素坐标，原图尺寸
            })
    return detections


def draw_detections(img_bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    """在图上画bbox和标签"""
    out = img_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        color = COLORS.get(det["class_name"], (128, 128, 128))
        label = f'{det["class_name"]} {det["confidence"]:.2f}'
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 4)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def encode_image(img_bgr: np.ndarray) -> str:
    """BGR numpy → base64 PNG字符串"""
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf).decode("utf-8")


# ── 路由 ───────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse, summary="检测界面")
def root():
    html_path = Path(__file__).parent / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/health", summary="健康检查")
def health():
    return {"status": "ok", "model": MODEL_PATH.name, "classes": CLASS_NAMES}


@app.post("/detect", summary="目标检测")
async def detect(file: UploadFile = File(..., description="上传图片（jpg/png）")):
    """
    上传一张图片，返回：
    - `detections`: 检测结果列表（类别、置信度、bbox坐标）
    - `annotated_image`: base64编码的标注图（JPEG）
    - `inference_ms`: 纯模型推理耗时（毫秒）
    """
    # 读取上传文件
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(status_code=400, detail="仅支持 jpg/png 格式")

    raw = await file.read()
    img_pil = Image.open(io.BytesIO(raw)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    orig_h, orig_w = img_bgr.shape[:2]

    # 推理
    blob, scale, pad_x, pad_y = preprocess(img_bgr)
    t0 = time.perf_counter()
    output = session.run([output_name], {input_name: blob})[0]
    inference_ms = (time.perf_counter() - t0) * 1000

    # 后处理
    detections = postprocess(output, scale, pad_x, pad_y, orig_h, orig_w)

    # 画框
    annotated = draw_detections(img_bgr, detections)
    encoded   = encode_image(annotated)

    return JSONResponse({
        "detections":      detections,
        "annotated_image": encoded,
        "inference_ms":    round(inference_ms, 2),
        "image_size":      {"width": orig_w, "height": orig_h},
    })