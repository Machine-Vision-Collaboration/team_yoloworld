import cv2
from ultralytics import YOLO

# =========================
# 路径配置
# =========================
MODEL_PATH = r"E:\yolo_code\models\best_cas.pt"
VIDEO_PATH = r"E:\yolo_code\demo_videos\test.mp4"
OUTPUT_PATH = r"E:\yolo_code\demo_videos\output_tracked.mp4"

# =========================
# 参数配置
# =========================
CONF_TH = 0.35      # 置信度阈值，演示视频可适当低一点
IOU_TH = 0.5        # NMS 阈值
IMG_SIZE = 640

# =========================
# 加载模型
# =========================
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"无法打开视频：{VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    # 使用 track 模式，让框更稳定地跟随目标
    results = model.track(
        source=frame,
        conf=CONF_TH,
        iou=IOU_TH,
        imgsz=IMG_SIZE,
        persist=True,
        verbose=False,
        tracker="bytetrack.yaml"
    )

    annotated_frame = results[0].plot()

    # 可选：左上角显示帧号
    cv2.putText(
        annotated_frame,
        f"Frame: {frame_id}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    writer.write(annotated_frame)

cap.release()
writer.release()

print(f"处理完成，输出视频保存到：{OUTPUT_PATH}")