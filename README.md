# 🍿 Snack Detection Project (零食检测系统)

基于 **YOLO** 目标检测算法构建的零食识别与计数系统。本项目实现了从数据训练、模型评估到 Web 可视化展示的全流程，能够实时检测图像中的零食种类并统计数量。

## ✨ 主要功能

- **🎯 高精度检测**：使用优化的 YOLO 模型，准确识别多种零食类别。
- **📊 实时可视化**：通过 Web 界面上传图像，实时显示检测框、类别及置信度。
- **📈 训练与评估**：包含完整的训练脚本和评估工具，支持自定义数据集。
- **💾 模型管理**：自动保存最佳模型 (`best_snack.pt`)，方便部署。
- **🚀 轻量级部署**：基于 Flask 的轻量级 Web 服务，易于扩展。

## 📂 项目结构

```text
snack_detection/
├── configs/                # 配置文件
│   └── snack_prices.json   # 零食价格/类别配置
├── models/                 # 模型权重
│   └── best_snack.pt       # ✅ 最佳训练模型
├── scripts/                # 核心脚本
│   ├── train.py            # 训练脚本
│   ├── evaluate.py         # 评估脚本
│   └── visualize_results.py # 结果可视化工具
├── static/                 # Web 静态资源
│   └── index.html          # 前端展示页面
├── uploads/                # (本地) 用户上传的临时图片 (*.gitignore)
├── runs/                   # (本地) 训练日志与结果 (*.gitignore)
├── snack_app.py            # Web 应用入口
├── .gitignore              # Git 忽略规则
└── README.md               # 项目说明文档
```

## 🚀 快速开始

### 1. 环境准备

确保已安装 Python 3.8+ 和必要的依赖库：

```bash
pip install ultralytics opencv-python flask torch torchvision
```

### 2. 运行训练 (可选)

如果你需要重新训练模型：

```bash
python scripts/train.py --data data/snack.yaml --epochs 100 --imgsz 640
```
*训练完成后，最佳模型会自动保存在 `models/best_snack.pt`。*

### 3. 启动 Web 应用

启动本地服务器进行演示：

```bash
python snack_app.py
```

然后在浏览器访问：`http://127.0.0.1:5000`

### 4. 运行评估

对测试集进行评估：

```bash
python scripts/evaluate.py --weights models/best_snack.pt
```

## ⚙️ 配置说明

- **类别配置**：修改 `configs/snack_prices.json` 可以调整零食的类别名称或关联价格信息。
- **模型路径**：默认读取 `models/best_snack.pt`，如需更换模型，请修改 `snack_app.py` 中的加载路径。

## 📷 效果展示

> 此处可放置检测效果的截图。
> (由于测试图片 `test_image.jpg` 已从仓库移除以节省空间，请在本地运行项目查看实时效果)

## 📝 注意事项

- `runs/` 和 `uploads/` 目录包含训练日志和临时上传文件，已通过 `.gitignore` 忽略，不会上传到仓库。
- Jupyter Notebook 的自动备份文件 (`.ipynb_checkpoints`) 也已忽略，保持仓库整洁。
- 模型文件 `best_snack.pt` 已包含在仓库中，无需重新下载。

## 🤝 贡献者

- **项目名称**: Snack Detection
- **开发时间**: 2026
- **核心框架**: PyTorch / Ultralytics YOLO / Flask

---
*Made with ❤️ for Snack Lovers*
```

### 📝 最后一步：提交新的 README

保存好上面的内容后，执行：

```bash
git add README.md
git commit -m "docs: 更新 README 文档，移除测试图片引用并优化结构"
git push
```

这样你的仓库就既干净又专业了！