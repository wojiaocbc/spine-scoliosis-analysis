# 脊柱侧弯智能分析系统 (Scoliosis AI Analysis)

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-red.svg)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Pose-orange.svg)](https://docs.ultralytics.com/)
[![Flask](https://img.shields.io/badge/Flask-3.x-green.svg)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)

基于 YOLOv8-Pose 的脊柱侧弯智能分析系统。上传脊柱 X 光片，自动检测 18 个椎体（C7-L5）关键点，计算 Cobb 角、C7 偏移、T1 倾斜等临床参数，并调用 DeepSeek/豆包大模型生成结构化医学报告。支持 DICOM 医学影像标准。

## ✨ 功能特性

- 🦴 **18 椎体检测** — YOLOv8-Pose 关键点检测，PCK@0.05 指标评估
- 📏 **4 项临床参数** — 胸/腰椎 Cobb 角、C7 铅垂线偏移、T1 倾斜角
- 🤖 **双 LLM 报告** — DeepSeek（文本）+ 豆包（视觉），AI 结构化医学诊断
- 📄 **PDF 报告导出** — 含检测可视化、参数表、AI 诊断的完整报告
- 🏥 **DICOM 支持** — 读取 DICOM 格式，自动提取患者元数据
- 📊 **治疗对比** — 多次检查 Cobb 角趋势图（Chart.js），追踪治疗效果
- 💾 **患者管理** — SQLite 持久化患者信息与检查记录
- 🛡️ **安全加固** — API 限流、文件校验、输入清洗
- 🐳 **Docker 部署** — 一键编排 Nginx + Flask + PyTorch

## 🚀 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 API Key
cp .env.example .env  # 编辑填入 DEEPSEEK_API_KEY

# 3. 放置模型文件到 results/models/spine_detection/weights/best.pt

# 4. 启动
TORCH_FORCE_WEIGHTS_ONLY_LOAD=0 python app.py
# 访问 http://localhost:5000
```

Docker 部署：`docker compose up -d`（在项目根目录）

## 📡 API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 分析页面 |
| `/analyze` | POST | 上传 X 光片，执行分析 |
| `/patients` | GET | 患者列表 |
| `/patients/:id` | GET | 患者详情 + 检查历史 |
| `/patients/:id/examinations` | GET | 检查记录（用于前后对比） |

## 🧪 测试

```bash
pytest tests/ -v
```

## 📏 测量参数

| 参数 | 依赖椎体 | 临床意义 |
|------|---------|---------|
| 胸椎 Cobb 角 | T5 + T12 | 胸段侧弯程度 |
| 腰椎 Cobb 角 | T12 + L4 | 腰段侧弯程度 |
| C7 铅垂线偏移 | C7 + L5 | 脊柱矢状面平衡 |
| T1 倾斜角 | T1 | 上胸椎倾斜程度 |

## 📂 项目结构

```
web/
├── app.py              # Flask 主应用（含内嵌前端）
├── inference.py        # YOLOv8-Pose 椎体检测
├── cobb_angle.py       # Cobb 角计算
├── c7_pl_cspl.py       # C7 铅垂线偏移
├── t1_tilt.py          # T1 倾斜角
├── curve_fitting.py    # 脊柱曲线拟合
├── llm_report.py       # AI 报告生成 (DeepSeek/豆包)
├── pdf_report.py       # PDF 报告导出 (ReportLab)
├── dicom_loader.py     # DICOM 解析 (pydicom)
├── models.py           # SQLAlchemy 数据模型
├── rate_limiter.py     # API 限流 + 文件校验
├── tests/              # 单元测试
├── Dockerfile          # 容器构建
└── requirements.txt    # Python 依赖
```

## ⚠️ 免责声明

本系统仅供教学、科研和辅助诊断使用，**不可作为临床诊断的唯一依据**。

## 📄 License

MIT License © 2026 蔡秉辰
