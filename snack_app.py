import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from ultralytics import YOLO, YOLOWorld
import cv2
import numpy as np
import base64
import io
from PIL import Image
import json
import time
import requests
from dotenv import load_dotenv

# 加载 .env 环境变量
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

app = Flask(__name__)
CORS(app)

# ================= 配置与全局变量 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best_snack_after_added.pt')##修改用什么微调后的模型
PRICE_FILE = os.path.join(BASE_DIR, 'configs', 'snack_prices.json')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
model = None
world_model = None

# 从环境变量获取 API Key
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY") # 预留，如果你以后想切换模型

if not DEEPSEEK_API_KEY:
    print("⚠️ 警告: 未找到 DEEPSEEK_API_KEY，请检查 .env 文件")

DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"

model = None
price_map = {}
ALL_CATEGORIES = []
# 会话存储：{ session_id: { 'image_path': ..., 'last_detections': [...], 'chat_history': [...] } }
session_store = {}

# ================= 初始化函数 =================

def load_model():
    global model, world_model, ALL_CATEGORIES

    if os.path.exists(MODEL_PATH):
        try:
            model = YOLO(MODEL_PATH)
            ALL_CATEGORIES = list(model.names.values())
            print(f"✅ 零食模型加载成功 | 类别数: {len(ALL_CATEGORIES)}")
            print(f"   类别列表: {ALL_CATEGORIES}")
        except Exception as e:
            print(f"❌ 零食模型加载失败: {e}")
            return False
    else:
        print(f"❌ 未找到零食模型: {MODEL_PATH}")
        return False

    try:
        wworld_model = YOLOWorld(os.path.join(BASE_DIR, "models", "yolov8s-worldv2.pt"))
        world_model.set_classes([
            "table", "desk", "cup", "bottle", "phone",
            "keyboard", "mouse", "book", "laptop",
            "plate", "bag", "box"
        ])
        print("✅ YOLO-World 场景模型加载成功")
    except Exception as e:
        world_model = None
        print(f"⚠️ YOLO-World 场景模型加载失败，仅使用零食模型: {e}")

    return True

def load_prices():
    global price_map
    if os.path.exists(PRICE_FILE):
        try:
            with open(PRICE_FILE, 'r', encoding='utf-8') as f:
                content = f.read()
                try:
                    price_map = json.loads(content)
                except json.JSONDecodeError:
                    # 兼容非标准 JSON (key:value)
                    price_map = {}
                    for line in content.split('\n'):
                        if ':' in line:
                            k, v = line.split(':', 1)
                            try:
                                price_map[k.strip()] = float(v.strip())
                            except ValueError:
                                pass
            print(f"💰 价格表加载成功 | 商品数: {len(price_map)}")
            return True
        except Exception as e:
            print(f"❌ 价格表读取失败: {e}")
    return False

# 启动时加载
load_model()
load_prices()

def get_item_info(class_name):
    """获取商品完整信息，支持模糊匹配"""
    if class_name in price_map:
        return price_map[class_name]

    for k, v in price_map.items():
        if k in class_name or class_name in k:
            return v

    return {
        "price": 5.0,
        "display_name": class_name,
        "type": "unknown",
        "health": "unknown"
    }


def get_price(class_name):
    return get_item_info(class_name)["price"]


def get_display_name(class_name):
    return get_item_info(class_name)["display_name"]

# ================= DeepSeek 智能核心 =================

def call_deepseek_agent(session_id, user_message, last_detections):
    """
    调用 DeepSeek 分析用户意图，返回结构化控制指令
    """
    if not DEEPSEEK_API_KEY:
        return {"error": "API Key missing", "intent": "chat", "reply": "系统未配置 AI Key，无法理解复杂指令。"}

    # 构建上下文文本
    context_text = "当前没有识别到任何商品。"
    if last_detections:
        items_summary = ", ".join([f"{d['class']} (¥{d['price']})" for d in last_detections])
        context_text = f"当前图片中识别到的商品清单: [{items_summary}]"

    # 系统提示词 (System Prompt)
    system_prompt = f"""
你是一个智能零食结算系统的 AI 助手。
你的核心任务是理解用户的自然语言指令，并将其转化为对商品列表的过滤操作。

【可用商品类别列表】(必须严格使用以下英文名称):
{ALL_CATEGORIES}

【当前状态】
{context_text}

【任务要求】
请分析用户输入，判断意图，并返回一个标准的 JSON 对象（不要包含 markdown 标记）：
{{
    "intent": "chat" | "filter",
    "reply": "给用户的自然语言回复（中文）",
    "action_params": {{
        "exclude": [],  // 需要排除的类别英文名列表
        "include": [],  // 需要保留的类别英文名列表 (如果为空则不限制)
        "need_re_run": true/false // 是否需要基于原图重新执行过滤逻辑
    }}
}}

【示例】
用户: "帮我把酸奶去掉"
输出: {{"intent": "filter", "reply": "好的，已为您移除所有酸奶类商品。", "action_params": {{"exclude": ["Yogurt", "Yogurt_Drink"], "include": [], "need_re_run": true}}}}

用户: "只要饼干和巧克力"
输出: {{"intent": "filter", "reply": "没问题，只保留饼干和巧克力。", "action_params": {{"exclude": [], "include": ["Mini_Milk_Biscuits", "Chocolate"], "need_re_run": true}}}}

用户: "这些一共多少钱？"
输出: {{"intent": "chat", "reply": "正在为您计算... 当前清单总价为 XX 元。", "action_params": {{"exclude": [], "include": [], "need_re_run": false}}}}

用户: "你好"
输出: {{"intent": "chat", "reply": "你好！请上传图片或告诉我如何调整商品清单。", "action_params": {{"exclude": [], "include": [], "need_re_run": false}}}}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]

    try:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}"
        }
        payload = {
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": 0.1,
            "response_format": {"type": "json_object"}
        }
        # 增加超时时间到 60 秒，并增加重试逻辑
        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                print(f"🧠 正在呼叫 DeepSeek (尝试 {attempt+1}/{max_retries+1})...")
                response = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=60)
                response.raise_for_status()
                break # 成功则跳出循环
            except requests.exceptions.RequestException as e:
                if attempt == max_retries:
                    raise e # 最后一次失败则抛出异常
                print(f"⚠️ 网络波动，稍后重试... ({e})")
                time.sleep(2) # 等待 2 秒再试
        #response = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=15)
        response.raise_for_status()
        res_data = response.json()
        
        content = res_data['choices'][0]['message']['content']
        # 清理可能的 markdown 包裹
        content = content.replace("```json", "").replace("```", "").strip()
        
        result = json.loads(content)
        return result
        
    except Exception as e:
        print(f"❌ DeepSeek 调用异常: {e}")
        return {
            "intent": "chat",
            "reply": f"AI 思考超时或出错 ({str(e)})，请尝试更简单的指令。",
            "action_params": {"exclude": [], "include": [], "need_re_run": False}
        }

# ================= 路由定义 =================

@app.route('/')
def index():
    return send_from_directory(STATIC_DIR, 'index.html')

@app.route('/detect', methods=['POST'])
def detect():
    """处理图片检测和重检测（带过滤参数）"""
    session_id = request.form.get('session_id', 'default')
    reuse_flag = request.form.get('reuse', 'false') == 'true'
    
    # 获取 DeepSeek 生成的过滤参数
    exclude_str = request.form.get('exclude', '')
    include_str = request.form.get('include', '')
    
    exclude_list = [x.strip() for x in exclude_str.split(',') if x.strip()]
    include_list = [x.strip() for x in include_str.split(',') if x.strip()]

    image_path = None
    image = None

    # 1. 确定图片来源
    if reuse_flag and session_id in session_store and session_store[session_id].get('image_path'):
        image_path = session_store[session_id]['image_path']
        try:
            image = Image.open(image_path).convert('RGB')
        except:
            return jsonify({'error': 'Cached image not found'}), 404
    else:
        file = request.files.get('image') or request.files.get('file')
        if not file:
            return jsonify({'error': 'No image provided'}), 400
        
        timestamp = int(time.time())
        safe_filename = "".join(c for c in file.filename if c.isalnum() or c in '.-_')
        image_path = os.path.join(UPLOAD_FOLDER, f"{timestamp}_{safe_filename}")
        file.save(image_path)
        image = Image.open(image_path).convert('RGB')
        
        # 初始化会话
        session_store[session_id] = {
            'image_path': image_path,
            'last_detections': [],
            'chat_history': []
        }

    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500

    # 2. YOLO 推理
    results = model.predict(source=image, conf=0.50, save=False, verbose=False)
    result = results[0]
    world_detections = []

    if world_model is not None:
        try:
            world_results = world_model.predict(
                source=image,
                conf=0.25,
                save=False,
                verbose=False,
                device="cpu"
            )
            world_result = world_results[0]

            if world_result.boxes is not None:
                for box in world_result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    class_name = world_result.names[cls_id]

                    world_detections.append({
                        "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        "confidence": round(conf, 3),
                        "class": class_name
                    })
        except Exception as e:
            print(f"⚠️ YOLO-World 场景识别失败: {e}")

    filtered_detections = []
    
    if result.boxes is not None:
        for i, box in enumerate(result.boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = result.names[cls_id]
            
            # 过滤逻辑
            if exclude_list and class_name in exclude_list:
                continue
            if include_list and class_name not in include_list:
                continue
            
            item_info = get_item_info(class_name)

            filtered_detections.append({
                'box': [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                'confidence': round(conf, 3),
                'class': class_name,
                'display_name': item_info['display_name'],
                'price': item_info['price'],
                'type': item_info['type'],
                'health': item_info['health'],
                'class_id': cls_id
            })

    # 3. 绘制结果图 (只画过滤后的)
        # ================= 极简绘图 (仅英文，稳定不崩) =================
    img_array = np.array(image)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    for det in filtered_detections:
        x1, y1, x2, y2 = map(int, det['box'])
        # 标签格式：类别 价格 (纯英文 + 数字，cv2 默认字体完美支持)
        label = f"{det['class']} ${det['price']}" 
        
        color = (0, 255, 0) # 绿色
        
        # 1. 画框
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
        
        # 2. 画文字背景 (黑色小矩形，让字更清楚)
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img_bgr, (x1, y1 - text_height - 5), (x1 + text_width, y1), (0, 0, 0), -1)
        
        # 3. 画文字 (白色字，或者绿色字)
        cv2.putText(img_bgr, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # 转回 RGB 并编码
    img_rgb_final = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    buffered = io.BytesIO()
    Image.fromarray(img_rgb_final).save(buffered, format="JPEG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
    # =========================================================
    
    # 4. 更新会话状态
    session_store[session_id]['last_detections'] = filtered_detections
    session_store[session_id]['last_image_base64'] = f"data:image/jpeg;base64,{img_base64}"

    summary = generate_vlm_summary(filtered_detections, world_detections, image.size)
    
    return jsonify({
        'detections': filtered_detections,
        'image_base64': f"data:image/jpeg;base64,{img_base64}",
        'status': 'success',
        'count': len(filtered_detections),
        'summary': summary, 
        'message': f"Filtered by exclude:{exclude_list}, include:{include_list}" if (exclude_list or include_list) else "Original detection"
    })

@app.route('/chat', methods=['POST'])
def chat():
    """处理聊天请求，调用 DeepSeek 进行意图识别"""
    data = request.json
    message = data.get('message', '').strip()
    session_id = data.get('session_id', 'default')
    
    if not message:
        return jsonify({'reply': '...', 'action': 'chat_only'})

    # 获取上下文
    context = session_store.get(session_id, {})
    last_detections = context.get('last_detections', [])

    # 1. 调用 DeepSeek
    ai_response = call_deepseek_agent(session_id, message, last_detections)
    
    reply_text = ai_response.get('reply', '收到。')
    intent = ai_response.get('intent', 'chat')
    params = ai_response.get('action_params', {})
    
    response_payload = {
        'reply': reply_text,
        'action': 'chat_only'
    }

    # 2. 如果 DeepSeek 决定需要过滤/重识别
    if intent == 'filter' and params.get('need_re_run', False):
        exclude_str = ','.join(params.get('exclude', []))
        include_str = ','.join(params.get('include', []))
        
        # 指示前端去调用 /detect 接口并带上参数
        response_payload['action'] = 're_detect'
        response_payload['params'] = {
            'reuse': True,
            'session_id': session_id,
            'exclude': exclude_str,
            'include': include_str
        }
        
        # 记录对话历史 (可选，用于更高级的上下文)
        if 'chat_history' not in context:
            context['chat_history'] = []
        context['chat_history'].append({"role": "user", "content": message})
        context['chat_history'].append({"role": "assistant", "content": reply_text})

    return jsonify(response_payload)

def get_position_label(box, image_size):
    """根据检测框中心点判断图像位置"""
    w, h = image_size
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    if cx < w / 3:
        x_pos = "左侧"
    elif cx > w * 2 / 3:
        x_pos = "右侧"
    else:
        x_pos = "中间"

    if cy < h / 3:
        y_pos = "上方"
    elif cy > h * 2 / 3:
        y_pos = "下方"
    else:
        y_pos = "中部"

    if x_pos == "中间" and y_pos == "中部":
        return "画面中央"
    return f"画面{y_pos}{x_pos}"


def generate_vlm_summary(detections, image_size):
    """轻量 VLM 描述：YOLO框信息 + 类别 + 空间位置 -> 中文描述"""
    if not detections:
        return "本次没有识别到商品。画面中未检测到明确的零食目标。"

    # 先保留原来的统计总结
    base_summary = generate_summary(detections)

    # 生成空间位置描述
    position_parts = []
    for d in detections:
        name = d.get("display_name", d.get("class", "商品"))
        pos = get_position_label(d["box"], image_size)
        conf = d.get("confidence", 0)
        position_parts.append(f"{pos}有一个{name}，置信度约{round(conf * 100, 1)}%")

    # 避免太长，只展示前 5 个
    if len(position_parts) > 5:
        position_text = "；".join(position_parts[:5]) + f"；另外还检测到{len(position_parts) - 5}个目标。"
    else:
        position_text = "；".join(position_parts) + "。"

    vlm_summary = (
        base_summary
        + " 从空间位置看，"
        + position_text
    )

    return vlm_summary

def get_position_label(box, image_size):
    w, h = image_size
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    if cx < w / 3:
        x_pos = "左侧"
    elif cx > w * 2 / 3:
        x_pos = "右侧"
    else:
        x_pos = "中间"

    if cy < h / 3:
        y_pos = "上方"
    elif cy > h * 2 / 3:
        y_pos = "下方"
    else:
        y_pos = "中部"

    if x_pos == "中间" and y_pos == "中部":
        return "画面中央"
    return f"画面{y_pos}{x_pos}"


def generate_vlm_summary(snack_detections, world_detections, image_size):
    if not snack_detections:
        return "本次没有识别到目标零食。"

    base_summary = generate_summary(snack_detections)

    scene_text = ""
    if world_detections:
        scene_names = []
        for d in world_detections:
            name = d["class"]
            if name not in scene_names:
                scene_names.append(name)

        if scene_names:
            scene_text = " YOLO-World 同时检测到画面中可能存在：" + "、".join(scene_names[:5]) + "。"

    position_parts = []
    for d in snack_detections:
        name = d.get("display_name", d.get("class", "商品"))
        pos = get_position_label(d["box"], image_size)
        position_parts.append(f"{pos}有一个{name}")

    position_text = " 从空间位置看，" + "；".join(position_parts[:5]) + "。"

    return base_summary + scene_text + position_text

def generate_summary(detections):
    """根据检测结果生成中文总结"""
    if not detections:
        return "本次没有识别到商品。"

    total_price = sum(d["price"] for d in detections)

    name_counts = {}
    type_counts = {}
    health_counts = {}

    for d in detections:
        name = d.get("display_name", d["class"])
        name_counts[name] = name_counts.get(name, 0) + 1

        item_type = d.get("type", "unknown")
        type_counts[item_type] = type_counts.get(item_type, 0) + 1

        health = d.get("health", "unknown")
        health_counts[health] = health_counts.get(health, 0) + 1

    item_parts = []
    for name, cnt in name_counts.items():
        item_parts.append(f"{name}{cnt}件")
    item_text = "、".join(item_parts)

    summary = f"识别到 {len(detections)} 件商品，分别是：{item_text}，总价约 {round(total_price, 2)} 元。"

    if health_counts.get("junk", 0) + health_counts.get("high_sugar", 0) >= 2:
        summary += " 当前高热量或高糖零食偏多，建议适量食用。"
    elif health_counts.get("healthy", 0) >= 2:
        summary += " 当前商品搭配相对健康。"
    elif type_counts.get("drink", 0) >= 2:
        summary += " 当前饮品类商品较多。"

    return summary

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🧠 智能零食识别系统 (DeepSeek Powered) 已启动")
    print(f"📂 工作目录: {BASE_DIR}")
    print(f"🔑 DeepSeek Key 状态: {'✅ 已加载' if DEEPSEEK_API_KEY else '❌ 缺失'}")
    print(f"🔑 DashScope Key 状态: {'✅ 已加载' if DASHSCOPE_API_KEY else '❌ 缺失'}")
    print("="*60)
    app.run(host='0.0.0.0', port=6006, debug=False, threaded=True)