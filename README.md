# 智能零食识别系统

基于 YOLOWorld + Qwen-VL + DeepSeek 的智能零食识别与购物结算系统。

## 项目结构
```
snack_detection/
├── snack_app.py       # Flask后端主程序
├── static/
│   └── index.html     # 前端页面
├── data/              # 数据集目录
├── models/            # 模型权重
├── configs/           # 训练配置
└── scripts/           # 工具脚本
```

## 快速开始

### 1. 安装依赖
```bash
pip install ultralytics flask flask-cors openai dashscope python-dotenv pillow
```

### 2. 下载模型文件
```bash
python -c "from ultralytics import YOLOWorld; YOLOWorld('yolov8s-worldv2.pt')"
```

### 3. 创建.env文件
在项目根目录创建 `.env` 文件，填入你自己的API Key：
```
DEEPSEEK_API_KEY=你的DeepSeek APIKey
DASHSCOPE_API_KEY=你的阿里云百炼APIKey
```

### 4. 运行
```bash
python snack_app.py
```

浏览器访问 `http://localhost:6006`

## 技术栈
- **YOLOWorld**: 开放词汇目标检测，识别零食位置和数量
- **Qwen-VL**: 视觉语言模型，生成图像详细描述
- **DeepSeek**: 大语言模型，多轮对话与购物结算
- **Flask**: 后端服务框架

## 团队分工
- 算法与系统（ytun-y）：模型训练、VLM接入、前后端开发
- 数据集（队友）：零食图片采集、数据清洗与标注
