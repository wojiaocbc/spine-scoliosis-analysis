# 脊柱侧弯智能分析系统 Dockerfile
# 基于 Python 3.11，包含 PyTorch + YOLOv8-ultralytics

FROM python:3.11-slim

LABEL maintainer="蔡秉辰"
LABEL description="脊柱侧弯智能分析系统 - YOLOv8-Pose 椎体检测 + AI 医学报告"

# 环境变量
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV TORCH_FORCE_WEIGHTS_ONLY_LOAD=0
ENV DEEPSEEK_API_KEY=""
ENV DOUBAO_API_KEY=""

WORKDIR /app

# 安装系统依赖（OpenCV 需要 libGL，中文字体需要 Noto）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    curl \
    fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖（分层缓存，重型依赖先装）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY app.py .
COPY models.py .
COPY inference.py .
COPY cobb_angle.py .
COPY curve_fitting.py .
COPY c7_pl_cspl.py .
COPY t1_tilt.py .
COPY llm_report.py .
COPY pdf_report.py .
COPY dicom_loader.py .
COPY rate_limiter.py .
COPY .env.example .

# 创建模型和数据目录
RUN mkdir -p results/models/spine_detection/weights \
    && mkdir -p uploads

# 健康检查
HEALTHCHECK --interval=60s --timeout=15s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:5000/ || exit 1

EXPOSE 5000

# 使用 Gunicorn 运行（1 worker 因为 PyTorch 模型占内存大）
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--timeout", "300", "app:app"]
