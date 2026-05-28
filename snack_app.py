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

# ================= 基础配置 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.getenv("SNACK_MODEL_PATH", os.path.join(BASE_DIR, "models", "best_snack_after_added.pt"))
WORLD_MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8s-worldv2.pt")
PRICE_FILE = os.path.join(BASE_DIR, "configs", "snack_prices.json")
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"

if not DEEPSEEK_API_KEY:
    print("⚠️ 警告: 未找到 DEEPSEEK_API_KEY，请检查 .env 文件。仅 YOLO 检测不受影响。")

model = None
world_model = None
price_map = {}
ALL_CATEGORIES = []
session_store = {}

WORLD_CLASSES = [
    "table", "desk", "countertop", "shelf",
    "cup", "bottle", "phone", "keyboard", "mouse",
    "book", "laptop", "plate", "bag", "box",
    "mirror", "lamp", "chair",
    "person", "hand", "face", "clothes"
]

WORLD_CN = {
    "table": "桌子",
    "desk": "桌面",
    "countertop": "台面",
    "shelf": "货架",
    "cup": "杯子",
    "bottle": "瓶子",
    "phone": "手机",
    "keyboard": "键盘",
    "mouse": "鼠标",
    "book": "书本",
    "laptop": "电脑",
    "plate": "盘子",
    "bag": "袋子",
    "box": "盒子",
    "mirror": "镜子",
    "lamp": "台灯",
    "chair": "椅子",
}


# ================= 初始化函数 =================

WORLD_CN.update({
    "person": "人",
    "hand": "手",
    "face": "脸",
    "clothes": "衣服",
})

ENABLE_DYNAMIC_CONF = True
ENABLE_AREA_FILTER = True
ENABLE_SCENE_FILTER = True
RETURN_REMOVED_DETECTIONS = True

SNACK_CANDIDATE_CONF = 0.25
SNACK_ORIGINAL_CONF = 0.50
DEFAULT_CLASS_CONF = 0.45

CLASS_CONF_THRESHOLDS = {
    "instant_noodle": 0.52,
    "noodle": 0.52,
    "泡面": 0.52,
    "Instant_Noodles": 0.52,
    "drink": 0.50,
    "饮料": 0.50,
    "milk": 0.50,
    "牛奶": 0.50,
    "Yogurt": 0.48,
    "Yogurt_Drink": 0.48,
    "chips": 0.48,
    "薯片": 0.48,
    "Potato_Chips": 0.48,
    "Yat_Potato_Sticks": 0.48,
    "biscuit": 0.48,
    "饼干": 0.48,
    "Mini_Milk_Biscuits": 0.48,
    "Oreo": 0.48,
    "chocolate": 0.46,
    "巧克力": 0.46,
    "Chocolate": 0.46,
    "Eight_Treasures_Porridge": 0.48,
    "Fruit_Jelly": 0.48,
    "Spicy_Gluten_Strips": 0.50,
    "Liuliumei_Preserved_Plum": 0.50,
    "Ham_Sausage": 0.48,
    "Chicken_Feet": 0.48,
    "Dried_Mango": 0.48,
    "Sunflower_Seeds": 0.50,
    "Bread": 0.48,
    "Marinated_Tea_Egg": 0.48,
    "Lollipop": 0.50,
}

AREA_RULES = {
    "instant_noodle": {"max_area_ratio": 0.35},
    "noodle": {"max_area_ratio": 0.35},
    "泡面": {"max_area_ratio": 0.35},
    "Instant_Noodles": {"max_area_ratio": 0.35},
    "drink": {"max_area_ratio": 0.45},
    "饮料": {"max_area_ratio": 0.45},
    "Yogurt": {"max_area_ratio": 0.45},
    "Yogurt_Drink": {"max_area_ratio": 0.45},
}

NEGATIVE_WORLD_CLASSES = [
    "person", "hand", "face", "clothes",
    "phone", "keyboard", "mouse", "book", "laptop"
]

POSITIVE_WORLD_CLASSES = [
    "table", "desk", "countertop", "shelf",
    "plate", "bag", "box"
]

PERSON_OVERLAP_TH = 0.45
OBJECT_OVERLAP_TH = 0.50
POSITIVE_SCENE_OVERLAP_TH = 0.08
SCENE_REMOVE_CONF_MARGIN = 0.08


def load_model():
    """加载零食检测模型和 YOLO-World 场景模型"""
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
        # 优先读取 models 目录下的本地模型；没有则允许 ultralytics 自动下载
        world_weight = WORLD_MODEL_PATH if os.path.exists(WORLD_MODEL_PATH) else "yolov8s-worldv2.pt"
        world_model = YOLOWorld(world_weight)
        world_model.set_classes(WORLD_CLASSES)
        print(f"✅ YOLO-World 场景模型加载成功 | 权重: {world_weight}")
    except Exception as e:
        world_model = None
        print(f"⚠️ YOLO-World 场景模型加载失败，仅使用零食模型: {e}")

    return True


def load_prices():
    """加载价格与商品信息"""
    global price_map
    if os.path.exists(PRICE_FILE):
        try:
            with open(PRICE_FILE, "r", encoding="utf-8") as f:
                content = f.read()
                try:
                    price_map = json.loads(content)
                except json.JSONDecodeError:
                    price_map = {}
                    for line in content.split("\n"):
                        if ":" in line:
                            k, v = line.split(":", 1)
                            try:
                                price_map[k.strip()] = float(v.strip())
                            except ValueError:
                                pass
            print(f"💰 价格表加载成功 | 商品数: {len(price_map)}")
            return True
        except Exception as e:
            print(f"❌ 价格表读取失败: {e}")
    else:
        print(f"⚠️ 未找到价格表: {PRICE_FILE}")
    return False


load_model()
load_prices()


# ================= 商品信息工具 =================

def get_item_info(class_name):
    """获取商品完整信息，支持模糊匹配"""
    if class_name in price_map:
        info = price_map[class_name]
        if isinstance(info, dict):
            return info
        return {
            "price": float(info),
            "display_name": class_name,
            "type": "unknown",
            "health": "unknown"
        }

    for k, v in price_map.items():
        if k in class_name or class_name in k:
            if isinstance(v, dict):
                return v
            return {
                "price": float(v),
                "display_name": class_name,
                "type": "unknown",
                "health": "unknown"
            }

    return {
        "price": 5.0,
        "display_name": class_name,
        "type": "unknown",
        "health": "unknown"
    }


# ================= 空间关系与轻量 VLM 描述 =================

def get_position_label(box, image_size):
    """根据检测框中心点判断图像粗略位置"""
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


def box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def intersection_area(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def get_class_threshold(class_name):
    return CLASS_CONF_THRESHOLDS.get(class_name, DEFAULT_CLASS_CONF)


def get_box_area_ratio(box, image_size):
    image_w, image_h = image_size
    image_area = max(float(image_w * image_h), 1.0)
    return box_area(box) / image_area


def should_remove_by_area(det, image_size):
    class_name = det.get("class", "")
    rule = AREA_RULES.get(class_name)
    if not rule:
        return False, None

    area_ratio = get_box_area_ratio(det["box"], image_size)
    max_area_ratio = rule.get("max_area_ratio")
    if max_area_ratio is not None and area_ratio > max_area_ratio:
        return True, {
            "reason": "area_too_large",
            "area_ratio": round(area_ratio, 4),
            "max_area_ratio": max_area_ratio,
        }
    return False, {
        "area_ratio": round(area_ratio, 4),
        "max_area_ratio": max_area_ratio,
    }


def compute_overlap_ratio(box_a, box_b):
    if not box_a or not box_b or len(box_a) < 4 or len(box_b) < 4:
        return 0.0
    return intersection_area(box_a, box_b) / max(box_area(box_a), 1)


def clone_detection(det):
    copied = dict(det)
    if "box" in copied:
        copied["box"] = list(copied["box"])
    return copied


def mark_removed(det, reason, **extra):
    removed = clone_detection(det)
    removed["filter_reason"] = reason
    removed.update(extra)
    return removed


def apply_dynamic_conf_filter(detections, enabled=True):
    kept = []
    removed = []

    for det in detections:
        det = clone_detection(det)
        threshold = get_class_threshold(det.get("class", ""))
        det["class_threshold"] = threshold

        if enabled and float(det.get("confidence", 0)) < threshold:
            removed.append(mark_removed(det, "low_class_threshold"))
            continue

        det["filter_reason"] = "kept"
        kept.append(det)

    return kept, removed


def apply_area_filter(detections, image_size, enabled=True):
    kept = []
    removed = []

    for det in detections:
        det = clone_detection(det)
        det["area_ratio"] = round(get_box_area_ratio(det["box"], image_size), 4)
        remove, info = should_remove_by_area(det, image_size)
        if info:
            det.update(info)

        if enabled and remove:
            removed.append(mark_removed(det, "area_too_large"))
            continue

        kept.append(det)

    return kept, removed


def has_positive_scene_relation(snack_box, world_detections):
    sx, sy = box_center(snack_box)
    for scene in world_detections or []:
        if scene.get("class") not in POSITIVE_WORLD_CLASSES:
            continue

        scene_box = scene.get("box", [])
        if not scene_box:
            continue

        if compute_overlap_ratio(snack_box, scene_box) >= POSITIVE_SCENE_OVERLAP_TH:
            return True

        x1, y1, x2, y2 = scene_box
        margin_x = max((x2 - x1) * 0.12, 20)
        margin_y = max((y2 - y1) * 0.12, 20)
        if (x1 - margin_x) <= sx <= (x2 + margin_x) and (y1 - margin_y) <= sy <= (y2 + margin_y):
            return True

    return False


def apply_scene_aware_filter(snack_detections, world_detections, image_size, enabled=True):
    kept = []
    removed = []

    for det in snack_detections:
        det = clone_detection(det)
        det["scene_support"] = has_positive_scene_relation(det["box"], world_detections)
        class_threshold = det.get("class_threshold", get_class_threshold(det.get("class", "")))
        confidence = float(det.get("confidence", 0))
        area_ratio = det.get("area_ratio", get_box_area_ratio(det["box"], image_size))
        remove_reason = None
        remove_extra = {}

        if enabled:
            for scene in world_detections or []:
                scene_class = scene.get("class", "")
                if scene_class not in NEGATIVE_WORLD_CLASSES:
                    continue

                overlap_ratio = compute_overlap_ratio(det["box"], scene.get("box", []))
                threshold = PERSON_OVERLAP_TH if scene_class in ["person", "hand", "face", "clothes"] else OBJECT_OVERLAP_TH
                high_conf_real_snack = confidence >= class_threshold + SCENE_REMOVE_CONF_MARGIN
                likely_large_false_positive = area_ratio >= 0.18
                if overlap_ratio > threshold and (not high_conf_real_snack or likely_large_false_positive):
                    remove_reason = f"overlap_with_{scene_class}"
                    remove_extra = {
                        "overlap_ratio": round(overlap_ratio, 4),
                        "overlap_threshold": threshold,
                        "world_class": scene_class,
                        "scene_remove_rule": "low_conf_or_large_box",
                    }
                    break

        if remove_reason:
            removed.append(mark_removed(det, remove_reason, **remove_extra))
            continue

        det["filter_reason"] = "kept"
        kept.append(det)

    return kept, removed


def filter_snack_detections(snack_detections, world_detections, image_size,
                            dynamic_conf=True, area_filter=True, scene_filter=True):
    removed_detections = []

    detections, removed = apply_dynamic_conf_filter(snack_detections, enabled=dynamic_conf)
    removed_detections.extend(removed)

    detections, removed = apply_area_filter(detections, image_size, enabled=area_filter)
    removed_detections.extend(removed)

    detections, removed = apply_scene_aware_filter(
        detections,
        world_detections,
        image_size,
        enabled=scene_filter and bool(world_detections)
    )
    removed_detections.extend(removed)

    return detections, removed_detections


def horizontal_relation(snack_box, scene_box):
    sx, sy = box_center(snack_box)
    ox, oy = box_center(scene_box)

    if sx < ox - (scene_box[2] - scene_box[0]) * 0.15:
        return "左侧"
    if sx > ox + (scene_box[2] - scene_box[0]) * 0.15:
        return "右侧"
    return "附近"


def infer_relation_to_scene(snack_box, scene):
    """根据两个检测框推断空间关系，不追求精确三维，只做可解释的二维关系"""
    scene_box = scene["box"]
    scene_name = WORLD_CN.get(scene["class"], scene["class"])

    inter = intersection_area(snack_box, scene_box)
    snack_area = max(box_area(snack_box), 1)
    cover_ratio = inter / snack_area

    sx, sy = box_center(snack_box)
    ox, oy = box_center(scene_box)

    scene_w = max(scene_box[2] - scene_box[0], 1)
    scene_h = max(scene_box[3] - scene_box[1], 1)

    # 桌面/台面：目标中心落在大框内或有较高覆盖，描述为在上面
    if scene["class"] in ["table", "desk", "countertop"] and cover_ratio > 0.15:
        side = horizontal_relation(snack_box, scene_box)
        if side == "附近":
            return f"位于{scene_name}上"
        return f"位于{scene_name}{side}"

    # 盒子、袋子、盘子：如果重叠明显，描述为在其上方/附近
    if scene["class"] in ["box", "bag", "plate"] and cover_ratio > 0.10:
        return f"靠近{scene_name}"

    # 镜子、台灯、手机等：根据中心点判断附近方向
    dx = abs(sx - ox) / scene_w
    dy = abs(sy - oy) / scene_h
    if dx < 1.2 and dy < 1.2:
        side = horizontal_relation(snack_box, scene_box)
        if sy > oy:
            vertical = "下方"
        else:
            vertical = "上方"
        if side == "附近":
            return f"在{scene_name}{vertical}附近"
        return f"在{scene_name}{side}附近"

    return ""


def choose_best_scene_relation(snack_box, world_detections):
    """给单个零食目标选择一个最合适的场景参照物"""
    if not world_detections:
        return ""

    candidates = []
    sx, sy = box_center(snack_box)

    for scene in world_detections:
        relation = infer_relation_to_scene(snack_box, scene)
        if not relation:
            continue

        ox, oy = box_center(scene["box"])
        dist = ((sx - ox) ** 2 + (sy - oy) ** 2) ** 0.5
        overlap = intersection_area(snack_box, scene["box"]) / max(box_area(snack_box), 1)

        # 优先大背景和有重叠的关系
        scene_priority = 0
        if scene["class"] in ["table", "desk", "countertop"]:
            scene_priority += 100
        if scene["class"] in ["box", "bag", "plate"]:
            scene_priority += 40

        score = scene_priority + overlap * 200 - dist * 0.01 + scene.get("confidence", 0) * 10
        candidates.append((score, relation))

    if not candidates:
        return ""

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def generate_summary(detections):
    """根据零食检测结果生成基础中文总结"""
    if not detections:
        return "本次没有识别到商品。"

    total_price = sum(float(d["price"]) for d in detections)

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

    item_parts = [f"{name}{cnt}件" for name, cnt in name_counts.items()]
    item_text = "、".join(item_parts)

    summary = f"识别到 {len(detections)} 件商品，分别是：{item_text}，总价约 {round(total_price, 2)} 元。"

    if health_counts.get("junk", 0) + health_counts.get("high_sugar", 0) >= 2:
        summary += " 当前高热量或高糖零食偏多，建议适量食用。"
    elif health_counts.get("healthy", 0) >= 2:
        summary += " 当前商品搭配相对健康。"
    elif type_counts.get("drink", 0) >= 2:
        summary += " 当前饮品类商品较多。"

    return summary


def generate_vlm_summary(snack_detections, world_detections, image_size):
    """双模型融合描述：零食识别 + YOLO-World 场景物体 + 空间关系"""
    if not snack_detections:
        if world_detections:
            scene_names = []
            for d in world_detections:
                cn = WORLD_CN.get(d["class"], d["class"])
                if cn not in scene_names:
                    scene_names.append(cn)
            return "本次没有识别到目标零食。YOLO-World 检测到画面中可能存在：" + "、".join(scene_names[:6]) + "。"
        return "本次没有识别到目标零食。"

    base_summary = generate_summary(snack_detections)

    scene_text = ""
    if world_detections:
        scene_names = []
        for d in world_detections:
            cn = WORLD_CN.get(d["class"], d["class"])
            if cn not in scene_names:
                scene_names.append(cn)
        if scene_names:
            scene_text = " YOLO-World 场景分支同时检测到：" + "、".join(scene_names[:6]) + "。"

    relation_parts = []
    for d in snack_detections:
        name = d.get("display_name", d.get("class", "商品"))
        pos = get_position_label(d["box"], image_size)
        relation = choose_best_scene_relation(d["box"], world_detections)

        if relation:
            relation_parts.append(f"{name}{relation}，整体处于{pos}")
        else:
            relation_parts.append(f"{pos}有一个{name}")

    if len(relation_parts) > 5:
        relation_text = " 从空间关系看，" + "；".join(relation_parts[:5]) + f"；另外还有{len(relation_parts) - 5}个目标。"
    else:
        relation_text = " 从空间关系看，" + "；".join(relation_parts) + "。"

    return base_summary + scene_text + relation_text


def run_snack_detection(image, exclude_list, include_list, imgsz=None, use_filter=True):
    """执行零食模型推理并返回过滤后的检测结果"""
    conf_th = SNACK_CANDIDATE_CONF if use_filter else SNACK_ORIGINAL_CONF
    if imgsz:
        results = model.predict(source=image, conf=conf_th, save=False, verbose=False, device="cpu", imgsz=imgsz)
    else:
        results = model.predict(source=image, conf=conf_th, save=False, verbose=False, device="cpu")

    result = results[0]
    filtered_detections = []

    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = result.names[cls_id]

            if exclude_list and class_name in exclude_list:
                continue
            if include_list and class_name not in include_list:
                continue

            item_info = get_item_info(class_name)

            filtered_detections.append({
                "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "confidence": round(conf, 3),
                "class": class_name,
                "display_name": item_info.get("display_name", class_name),
                "price": float(item_info.get("price", 5.0)),
                "type": item_info.get("type", "unknown"),
                "health": item_info.get("health", "unknown"),
                "class_id": cls_id
            })

    return filtered_detections


def run_world_detection(image):
    world_detections = []
    if world_model is None:
        return world_detections

    try:
        world_results = world_model.predict(source=image, conf=0.20, save=False, verbose=False, device="cpu")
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
                    "class": class_name,
                    "display_name": WORLD_CN.get(class_name, class_name)
                })
    except Exception as e:
        print(f"鈿狅笍 YOLO-World 鍦烘櫙璇嗗埆澶辫触: {e}")

    return world_detections


def build_live_counts(detections):
    """根据检测结果生成前端实时展示的统计"""
    counts = {}
    for det in detections:
        key = det.get("display_name", det.get("class", "未知"))
        if key not in counts:
            counts[key] = {
                "display_name": key,
                "count": 0
            }
        counts[key]["count"] += 1

    items = list(counts.values())
    items.sort(key=lambda x: x["count"], reverse=True)
    return items


# ================= DeepSeek 智能核心 =================

def call_deepseek_agent(session_id, user_message, last_detections):
    """调用 DeepSeek 分析用户意图，返回结构化控制指令"""
    if not DEEPSEEK_API_KEY:
        return {
            "error": "API Key missing",
            "intent": "chat",
            "reply": "系统未配置 AI Key，暂时只能完成图片识别与基础统计，无法理解复杂自然语言指令。",
            "action_params": {"exclude": [], "include": [], "need_re_run": False}
        }

    context_text = "当前没有识别到任何商品。"
    if last_detections:
        items_summary = ", ".join([f"{d['class']} (¥{d['price']})" for d in last_detections])
        context_text = f"当前图片中识别到的商品清单: [{items_summary}]"

    system_prompt = f"""
你是一个智能零食结算系统的 AI 助手。
你的核心任务是理解用户的自然语言指令，并将其转化为对商品列表的过滤操作。

【可用商品类别列表】必须严格使用以下英文名称：
{ALL_CATEGORIES}

【当前状态】
{context_text}

请返回标准 JSON，不要包含 markdown：
{{
    "intent": "chat" | "filter",
    "reply": "给用户的自然语言回复（中文）",
    "action_params": {{
        "exclude": [],
        "include": [],
        "need_re_run": true
    }}
}}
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

        response = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        res_data = response.json()
        content = res_data["choices"][0]["message"]["content"]
        content = content.replace("```json", "").replace("```", "").strip()
        return json.loads(content)

    except Exception as e:
        print(f"❌ DeepSeek 调用异常: {e}")
        return {
            "intent": "chat",
            "reply": f"AI 思考超时或出错，请尝试更简单的指令。",
            "action_params": {"exclude": [], "include": [], "need_re_run": False}
        }


# ================= 路由定义 =================

@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/detect", methods=["POST"])
def detect():
    """处理图片检测和重检测：前端只显示零食框，YOLO-World 只用于场景描述"""
    session_id = request.form.get("session_id", "default")
    reuse_flag = request.form.get("reuse", "false") == "true"
    use_filter = request.form.get("use_filter", "true").lower() == "true"

    exclude_str = request.form.get("exclude", "")
    include_str = request.form.get("include", "")

    exclude_list = [x.strip() for x in exclude_str.split(",") if x.strip()]
    include_list = [x.strip() for x in include_str.split(",") if x.strip()]

    image_path = None
    image = None

    if reuse_flag and session_id in session_store and session_store[session_id].get("image_path"):
        image_path = session_store[session_id]["image_path"]
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            return jsonify({"error": "Cached image not found"}), 404
    else:
        file = request.files.get("image") or request.files.get("file")
        if not file:
            return jsonify({"error": "No image provided"}), 400

        timestamp = int(time.time())
        safe_filename = "".join(c for c in file.filename if c.isalnum() or c in ".-_")
        image_path = os.path.join(UPLOAD_FOLDER, f"{timestamp}_{safe_filename}")
        file.save(image_path)
        image = Image.open(image_path).convert("RGB")

        session_store[session_id] = {
            "image_path": image_path,
            "last_detections": [],
            "last_world_detections": [],
            "chat_history": []
        }

    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    # 1. 零食模型推理：只负责前端框、购物清单和结算
    candidate_detections = run_snack_detection(image, exclude_list, include_list, use_filter=use_filter)

    # 2. YOLO-World 场景推理：不参与画框，只参与 VLM 描述
    world_detections = []
    if world_model is not None:
        try:
            world_results = world_model.predict(source=image, conf=0.20, save=False, verbose=False, device="cpu")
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
                        "class": class_name,
                        "display_name": WORLD_CN.get(class_name, class_name)
                    })
        except Exception as e:
            print(f"⚠️ YOLO-World 场景识别失败: {e}")

    # 3. 绘制结果图：只画零食检测框，不画 YOLO-World 框
    removed_detections = []
    if use_filter:
        filtered_detections, removed_detections = filter_snack_detections(
            candidate_detections,
            world_detections,
            image.size,
            dynamic_conf=ENABLE_DYNAMIC_CONF,
            area_filter=ENABLE_AREA_FILTER,
            scene_filter=ENABLE_SCENE_FILTER
        )
    else:
        filtered_detections = candidate_detections

    img_array = np.array(image)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    for det in filtered_detections:
        x1, y1, x2, y2 = map(int, det["box"])
        label = f"{det['class']} ${det['price']}"

        color = (0, 200, 83)
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)

        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        text_y1 = max(0, y1 - text_height - 8)
        cv2.rectangle(img_bgr, (x1, text_y1), (x1 + text_width + 4, y1), (0, 0, 0), -1)
        cv2.putText(img_bgr, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    img_rgb_final = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    buffered = io.BytesIO()
    Image.fromarray(img_rgb_final).save(buffered, format="JPEG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    session_store[session_id]["last_detections"] = filtered_detections
    session_store[session_id]["last_world_detections"] = world_detections
    session_store[session_id]["last_image_base64"] = f"data:image/jpeg;base64,{img_base64}"

    summary = generate_vlm_summary(filtered_detections, world_detections, image.size)

    scene_summary = ""
    if world_detections:
        scene_names = []
        for d in world_detections:
            n = d.get("display_name", d["class"])
            if n not in scene_names:
                scene_names.append(n)
        scene_summary = "、".join(scene_names[:8])

    return jsonify({
        "detections": filtered_detections,
        "candidate_detections": candidate_detections,
        "removed_detections": removed_detections if RETURN_REMOVED_DETECTIONS else [],
        "filter_config": {
            "use_filter": use_filter,
            "dynamic_conf": ENABLE_DYNAMIC_CONF and use_filter,
            "area_filter": ENABLE_AREA_FILTER and use_filter,
            "scene_filter": ENABLE_SCENE_FILTER and use_filter,
            "candidate_conf": SNACK_CANDIDATE_CONF if use_filter else SNACK_ORIGINAL_CONF
        },
        "world_detections": world_detections,
        "scene_objects": world_detections,
        "scene_summary": scene_summary,
        "image_base64": f"data:image/jpeg;base64,{img_base64}",
        "status": "success",
        "count": len(filtered_detections),
        "summary": summary,
        "message": f"Filtered by exclude:{exclude_list}, include:{include_list}" if (exclude_list or include_list) else "Original detection"
    })


@app.route("/detect_live", methods=["POST"])
def detect_live():
    """轻量实时检测：返回统计，不回传图片"""
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    file = request.files.get("image") or request.files.get("file")
    if not file:
        return jsonify({"error": "No image provided"}), 400
    use_filter = request.form.get("use_filter", "true").lower() == "true"

    try:
        image = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "Invalid image"}), 400

    candidate_detections = run_snack_detection(image, [], [], imgsz=640, use_filter=use_filter)
    world_detections = run_world_detection(image) if use_filter and ENABLE_SCENE_FILTER else []
    removed_detections = []
    if use_filter:
        detections, removed_detections = filter_snack_detections(
            candidate_detections,
            world_detections,
            image.size,
            dynamic_conf=ENABLE_DYNAMIC_CONF,
            area_filter=ENABLE_AREA_FILTER,
            scene_filter=ENABLE_SCENE_FILTER
        )
    else:
        detections = candidate_detections
    items = build_live_counts(detections)

    return jsonify({
        "items": items,
        "count": len(detections),
        "removed_detections": removed_detections if RETURN_REMOVED_DETECTIONS else [],
        "filter_config": {
            "use_filter": use_filter,
            "dynamic_conf": ENABLE_DYNAMIC_CONF and use_filter,
            "area_filter": ENABLE_AREA_FILTER and use_filter,
            "scene_filter": ENABLE_SCENE_FILTER and use_filter
        }
    })


@app.route("/chat", methods=["POST"])
def chat():
    """处理聊天请求，调用 DeepSeek 进行意图识别"""
    data = request.json or {}
    message = data.get("message", "").strip()
    session_id = data.get("session_id", "default")

    if not message:
        return jsonify({"reply": "...", "action": "chat_only"})

    context = session_store.get(session_id, {})
    last_detections = context.get("last_detections", [])

    ai_response = call_deepseek_agent(session_id, message, last_detections)

    reply_text = ai_response.get("reply", "收到。")
    intent = ai_response.get("intent", "chat")
    params = ai_response.get("action_params", {})

    response_payload = {
        "reply": reply_text,
        "action": "chat_only"
    }

    if intent == "filter" and params.get("need_re_run", False):
        exclude_str = ",".join(params.get("exclude", []))
        include_str = ",".join(params.get("include", []))

        response_payload["action"] = "re_detect"
        response_payload["params"] = {
            "reuse": True,
            "session_id": session_id,
            "exclude": exclude_str,
            "include": include_str
        }

        if "chat_history" not in context:
            context["chat_history"] = []
        context["chat_history"].append({"role": "user", "content": message})
        context["chat_history"].append({"role": "assistant", "content": reply_text})

    return jsonify(response_payload)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🧠 金象便利店智能零食识别系统已启动")
    print(f"📂 工作目录: {BASE_DIR}")
    print(f"🧾 零食模型: {MODEL_PATH}")
    print(f"🌍 YOLO-World 模型: {WORLD_MODEL_PATH if os.path.exists(WORLD_MODEL_PATH) else '自动下载/默认路径'}")
    print(f"🔑 DeepSeek Key 状态: {'✅ 已加载' if DEEPSEEK_API_KEY else '❌ 缺失'}")
    print(f"🔑 DashScope Key 状态: {'✅ 已加载' if DASHSCOPE_API_KEY else '❌ 缺失'}")
    print("=" * 60)
    app.run(host="0.0.0.0", port=6006, debug=False, threaded=True)
