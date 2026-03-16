# 智能零食识别系统

基于 YOLOWorld + Qwen-VL + DeepSeek 的智能零食识别与购物结算系统。

## 项目结构
```
snack_detection/
├── snack_app.py          # Flask后端主程序
├── static/
│   └── index.html        # 前端页面
├── data/                 # 数据集目录
│   ├── raw/              # 原始图片
│   ├── labeled/          # 标注后数据
│   └── dataset/          # 训练集/验证集/测试集
├── models/               # 模型权重
├── configs/              # 训练配置
├── outputs/              # 推理输出
└── scripts/              # 工具脚本
```

## 技术栈
- YOLOWorld: 开放词汇目标检测
- Qwen-VL: 视觉语言模型（图像描述）
- DeepSeek: 大语言模型（对话结算）
- Flask: 后端服务

## 环境配置
```bash
pip install ultralytics flask flask-cors openai dashscope python-dotenv pillow
```

## 运行
```bash
python snack_app.py
```

## 团队分工
- 算法与系统：模型训练、VLM接入、前后端开发
- 数据集：图片采集、数据清洗、标注
