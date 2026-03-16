import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
import io
import base64
from dotenv import load_dotenv
from openai import OpenAI
import dashscope
from dashscope import MultiModalConversation
from ultralytics import YOLOWorld

load_dotenv("/root/jewelry_project/.env")

app = Flask(__name__, static_folder="/root/jewelry_project/static")
CORS(app)

# DeepSeek客户端（负责结算对话）
deepseek_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# Qwen-VL客户端（负责看图描述）
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

# 加载YOLOWorld模型
print("正在加载YOLOWorld模型...")
model = YOLOWorld("/root/jewelry_project/yolov8s-worldv2.pt")
model.set_classes(["apple", "banana", "orange", "sandwich", "cake", "donut", "pizza", "hot dog", "bottle", "cup"])
print("模型加载完成！")

# 对话历史（多轮对话用）
conversation_history = []

def detect_objects(image_bytes):
    """YOLOWorld检测"""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(img)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    results = model.predict(source=img_bgr, conf=0.25, verbose=False)

    detections = []
    annotated = results[0].plot()

    for box in results[0].boxes:
        cls_id = int(box.cls)
        conf = float(box.conf)
        detections.append({
            "label": model.names.get(cls_id, f"object_{cls_id}"),
            "confidence": conf
        })

    _, buffer = cv2.imencode(".jpg", annotated)
    annotated_b64 = base64.b64encode(buffer).decode("utf-8")
    return detections, annotated_b64

def qwen_describe(image_bytes, question=None):
    """Qwen-VL直接看图描述"""
    img_b64 = base64.b64encode(image_bytes).decode("utf-8")

    text = question if question else "请只描述图片中的食物或商品，包括种类、数量、外观特征。不需要描述人物、背景或环境。"

    messages = [
        {
            "role": "user",
            "content": [
                {"image": f"data:image/jpeg;base64,{img_b64}"},
                {"text": text}
            ]
        }
    ]

    response = MultiModalConversation.call(
        model="qwen-vl-plus-latest",
        messages=messages
    )
    return response.output.choices[0].message.content[0]["text"]

def deepseek_chat(user_message, system_prompt=None):
    """DeepSeek多轮对话"""
    global conversation_history

    if system_prompt and len(conversation_history) == 0:
        conversation_history = [{"role": "system", "content": system_prompt}]

    conversation_history.append({"role": "user", "content": user_message})

    response = deepseek_client.chat.completions.create(
        model="deepseek-chat",
        messages=conversation_history
    )

    reply = response.choices[0].message.content
    conversation_history.append({"role": "assistant", "content": reply})
    return reply

@app.route("/")
def index():
    return send_from_directory("/root/jewelry_project/static", "index.html")

@app.route("/detect", methods=["POST"])
def detect():
    """图片上传：YOLOWorld画框 + Qwen-VL描述"""
    global conversation_history

    file = request.files.get("image")
    question = request.form.get("question", None)

    if not file:
        return jsonify({"error": "没有上传图片"}), 400

    image_bytes = file.read()

    # YOLOWorld画框
    detections, annotated_b64 = detect_objects(image_bytes)

    # Qwen-VL看图描述
    description = qwen_describe(image_bytes, question)

    # 初始化对话历史（带零食结算系统提示）
    from collections import Counter
    counts = Counter(d["label"] for d in detections)
    detection_text = "、".join([f"{v}个{k}" for k, v in counts.items()]) if counts else "未检测到物体"

    # 价格表
    price_table = {
        "apple": 3.0, "banana": 2.0, "orange": 4.0,
        "sandwich": 8.0, "cake": 15.0, "donut": 5.0,
        "pizza": 25.0, "hot dog": 6.0, "bottle": 3.5, "cup": 2.5
    }
    price_info = "\n".join([f"{k}：{v}元" for k, v in price_table.items()])

    conversation_history = [{
        "role": "system",
        "content": f"""你是一个智能零售收银助手。
当前画面中检测到的商品：{detection_text}
商品价格表：
{price_info}
你的任务：
1. 告诉用户检测到了哪些商品
2. 当用户说要购买某些商品时，根据价格表计算总价
3. 只关注商品本身，不描述人物或背景
4. 回答简洁，像收银员一样专业"""
    }]

    return jsonify({
        "detections": detections,
        "description": description,
        "annotated_image": annotated_b64
    })

@app.route("/chat", methods=["POST"])
def chat():
    """多轮对话接口"""
    data = request.get_json()
    user_message = data.get("message", "")

    if not user_message:
        return jsonify({"error": "消息为空"}), 400

    reply = deepseek_chat(user_message)
    return jsonify({"reply": reply})

@app.route("/detect_frame", methods=["POST"])
def detect_frame():
    """摄像头帧检测（只画框）"""
    data = request.get_json()
    image_b64 = data.get("frame")

    if not image_b64:
        return jsonify({"error": "没有图像数据"}), 400

    image_bytes = base64.b64decode(image_b64.split(",")[1])
    detections, annotated_b64 = detect_objects(image_bytes)

    return jsonify({
        "detections": detections,
        "annotated_image": annotated_b64
    })

@app.route("/reset", methods=["POST"])
def reset():
    """重置对话历史"""
    global conversation_history
    conversation_history = []
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    os.makedirs("/root/jewelry_project/static", exist_ok=True)
    app.run(host="0.0.0.0", port=6006, debug=False)
