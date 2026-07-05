"""
脊柱侧弯智能分析系统 — Flask版本
部署就绪版 | 宝塔面板兼容

安全说明：
  API Key 通过环境变量配置，不在代码中硬编码。
  部署前请复制 .env.example 为 .env 并填入真实密钥。
"""

import os
import json
from flask import Flask, render_template_string, request, jsonify
import numpy as np
import cv2
from pathlib import Path
import base64
import io
from PIL import Image
from datetime import datetime

# 加载 .env 文件（如果存在）
ENV_LOADED = False
try:
    from dotenv import load_dotenv
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    if os.path.exists(env_path):
        load_dotenv(env_path)
        ENV_LOADED = True
        print(f"✓ 已加载环境变量文件: {env_path}")
    else:
        print(f"⚠ 未找到 .env 文件: {env_path}")
        print("  请执行: cp .env.example .env  然后编辑填入 API Key")
        print("  或者在宝塔 Python 项目管理器中添加环境变量")
except ImportError:
    print("⚠ python-dotenv 未安装，无法自动加载 .env 文件")
    print("  请在宝塔 Python 项目管理器的【环境变量】中手动添加 API Key")
    print("  或执行: pip install python-dotenv")

from inference import SpineKeypointDetector
from cobb_angle import CobbAngleCalculator
from curve_fitting import SpineCurveFitter
from c7_pl_cspl import C7PlumbLineCalculator
from t1_tilt import T1TiltCalculator
from llm_report import SpineMedicalReportGenerator
from pdf_report import generate_pdf_report
from dicom_loader import DICOMLoader
from rate_limiter import spine_limiter, FileValidator, sanitize_input

# ── API 密钥配置（从环境变量读取）──────────────────────
DEEPSEEK_API_KEY = os.environ.get('DEEPSEEK_API_KEY', '')
DOUBAO_API_KEY = os.environ.get('DOUBAO_API_KEY', '')
DEEPSEEK_MODEL = os.environ.get('DEEPSEEK_MODEL', 'deepseek-v4-pro')
DOUBAO_MODEL = os.environ.get('DOUBAO_MODEL', 'doubao-seed-2-1-pro-260628')

# ── 启动时打印 API 配置状态 ────────────────────────────
def _mask_key(key: str) -> str:
    """遮盖 Key 的中间部分，只显示前6后4位"""
    if not key: return '(空)'
    if len(key) <= 12: return key[:4] + '****'
    return key[:6] + '****' + key[-4:]

print(f"  DeepSeek API Key: {_mask_key(DEEPSEEK_API_KEY)}")
print(f"  豆包 API Key:     {_mask_key(DOUBAO_API_KEY)}")
if not DEEPSEEK_API_KEY and not DOUBAO_API_KEY:
    print("⚠ 警告: 两个 API Key 均未配置，AI 报告生成将不可用！")
    print("  配置方法1: 编辑 /www/wwwroot/spine/web/.env 文件")
    print("  配置方法2: 宝塔 Python 项目管理器 → 环境变量")

app = Flask(__name__)

# ── 数据库配置 ────────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'spine.db')
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{DB_PATH}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

from models import db, Patient, Examination
db.init_app(app)

# ── 全局变量 ─────────────────────────────────────────────
detector = None
cobb_calc = None
curve_fitter = None
c7_calc = None
t1_calc = None
report_generator = None

# ── HTML 模板 ────────────────────────────────────────────
HTML_TEMPLATE = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>脊柱侧弯智能分析系统</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        /* ── Reset & Tokens ─────────────────────────── */
        :root {
            --bg-deep:       #0a0d11;
            --bg-surface:    #11161c;
            --bg-elevated:   #1a2028;
            --bg-input:      #151b23;
            --border:        #252d38;
            --border-focus:  #3a4a5c;
            --text-primary:  #e5ddd3;
            --text-secondary:#8b939e;
            --text-muted:    #5c6570;
            --accent:        #5ce0d4;
            --accent-dim:    #3a9e94;
            --accent-glow:   rgba(92, 224, 212, 0.12);
            --amber:         #d49162;
            --amber-glow:    rgba(212, 145, 98, 0.15);
            --green:         #5cb878;
            --red:           #d4645c;
            --radius-sm:     6px;
            --radius-md:     10px;
            --radius-lg:     16px;
            --font-display:  'DM Serif Display', Georgia, 'Noto Serif SC', serif;
            --font-body:     'Inter', -apple-system, 'PingFang SC', 'Microsoft YaHei', sans-serif;
            --font-mono:     'JetBrains Mono', 'SF Mono', 'Cascadia Code', Consolas, monospace;
            --transition:    180ms cubic-bezier(0.4, 0, 0.2, 1);
        }

        *, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }

        html { scroll-behavior: smooth; font-size: 16px; }
        body {
            font-family: var(--font-body);
            background: var(--bg-deep);
            color: var(--text-primary);
            line-height: 1.6;
            min-height: 100vh;
            -webkit-font-smoothing: antialiased;
            -moz-osx-font-smoothing: grayscale;
            background-image:
                radial-gradient(ellipse at 50% 0%, rgba(92,224,212,0.03) 0%, transparent 70%),
                radial-gradient(ellipse at 85% 20%, rgba(212,145,98,0.02) 0%, transparent 60%);
        }

        /* ── Typography ─────────────────────────────── */
        .display {
            font-family: var(--font-display);
            font-weight: 400;
            letter-spacing: -0.01em;
        }
        .mono {
            font-family: var(--font-mono);
            font-weight: 400;
        }

        /* ── Layout ─────────────────────────────────── */
        .page {
            max-width: 960px;
            margin: 0 auto;
            padding: 0 24px;
        }

        /* ── Header ─────────────────────────────────── */
        .header {
            padding: 48px 0 36px;
            text-align: center;
            border-bottom: 1px solid var(--border);
            margin-bottom: 40px;
        }
        .header-icon {
            display: inline-block;
            width: 44px; height: 44px;
            margin-bottom: 16px;
            border-radius: var(--radius-sm);
            background: linear-gradient(135deg, rgba(92,224,212,0.18), rgba(92,224,212,0.04));
            border: 1px solid rgba(92,224,212,0.2);
            line-height: 44px;
            font-size: 22px;
        }
        .header h1 {
            font-family: var(--font-display);
            font-size: 2.4rem;
            font-weight: 400;
            color: var(--text-primary);
            letter-spacing: -0.02em;
            margin-bottom: 6px;
        }
        .header .subtitle {
            font-size: 0.9rem;
            color: var(--text-secondary);
            font-weight: 400;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        /* ── Cards ──────────────────────────────────── */
        .card {
            background: var(--bg-surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            padding: 28px 32px;
            margin-bottom: 20px;
            transition: border-color var(--transition);
        }
        .card:hover {
            border-color: var(--border-focus);
        }
        .card-header {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 20px;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--border);
        }
        .card-header .step-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 28px; height: 28px;
            border-radius: var(--radius-sm);
            background: rgba(92,224,212,0.10);
            border: 1px solid rgba(92,224,212,0.18);
            color: var(--accent);
            font-size: 0.8rem;
            font-weight: 600;
            flex-shrink: 0;
        }
        .card-header h2 {
            font-size: 1.05rem;
            font-weight: 600;
            color: var(--text-primary);
            letter-spacing: -0.01em;
        }

        /* ── Upload Zone ────────────────────────────── */
        .upload-zone {
            position: relative;
            border: 2px dashed var(--border);
            border-radius: var(--radius-md);
            padding: 48px 24px;
            text-align: center;
            cursor: pointer;
            transition: all var(--transition);
            background: var(--bg-input);
            overflow: hidden;
        }
        .upload-zone:hover {
            border-color: var(--accent-dim);
            background: rgba(92,224,212,0.02);
        }
        .upload-zone.has-image {
            border-style: solid;
            border-color: var(--border);
            padding: 16px;
        }
        .upload-zone .upload-icon {
            font-size: 2.6rem;
            margin-bottom: 12px;
            opacity: 0.8;
            transition: transform var(--transition);
        }
        .upload-zone:hover .upload-icon {
            transform: translateY(-2px);
        }
        .upload-zone .upload-text {
            font-size: 0.95rem;
            color: var(--text-secondary);
            font-weight: 500;
        }
        .upload-zone .upload-hint {
            font-size: 0.78rem;
            color: var(--text-muted);
            margin-top: 6px;
        }
        .upload-zone input[type="file"] {
            position: absolute;
            inset: 0;
            opacity: 0;
            cursor: pointer;
        }
        .upload-zone .preview-img {
            max-width: 100%;
            max-height: 380px;
            border-radius: var(--radius-sm);
            display: block;
            margin: 0 auto;
            box-shadow: 0 0 60px rgba(92,224,212,0.08), 0 0 120px rgba(92,224,212,0.04);
        }

        /* ── Form Controls ──────────────────────────── */
        .form-row {
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 14px;
            margin-bottom: 18px;
        }
        .form-group { display: flex; flex-direction: column; gap: 5px; }
        .form-group label {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .form-group input,
        .form-group select {
            font-family: var(--font-body);
            font-size: 0.9rem;
            padding: 10px 14px;
            background: var(--bg-input);
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            color: var(--text-primary);
            transition: all var(--transition);
            outline: none;
        }
        .form-group input:focus,
        .form-group select:focus {
            border-color: var(--accent-dim);
            box-shadow: 0 0 0 3px var(--accent-glow);
        }
        .form-group select {
            cursor: pointer;
            appearance: none;
            background-image: url("data:image/svg+xml,%3csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' fill='none' stroke='%238b939e' stroke-width='2'%3e%3cpath d='m2 4 4 4 4-4'/%3e%3c/svg%3e");
            background-repeat: no-repeat;
            background-position: right 12px center;
            padding-right: 36px;
        }

        /* ── Radio & Checkbox ───────────────────────── */
        .option-row {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            margin-bottom: 18px;
        }
        .radio-option,
        .checkbox-option {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 10px 16px;
            background: var(--bg-input);
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            cursor: pointer;
            transition: all var(--transition);
            font-size: 0.88rem;
            user-select: none;
        }
        .radio-option:hover,
        .checkbox-option:hover {
            border-color: var(--border-focus);
        }
        .radio-option:has(input:checked),
        .checkbox-option:has(input:checked) {
            border-color: var(--accent-dim);
            background: rgba(92,224,212,0.06);
        }
        .radio-option input,
        .checkbox-option input {
            accent-color: var(--accent);
            width: 16px; height: 16px;
        }

        /* ── Button ─────────────────────────────────── */
        .btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            width: 100%;
            padding: 14px 28px;
            font-family: var(--font-body);
            font-size: 0.95rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            border: none;
            border-radius: var(--radius-sm);
            cursor: pointer;
            transition: all var(--transition);
            outline: none;
            position: relative;
            overflow: hidden;
        }
        .btn-primary {
            background: linear-gradient(135deg, #3a9e94, #2d7d74);
            color: #fff;
            box-shadow: 0 2px 12px rgba(58,158,148,0.25);
        }
        .btn-primary:hover {
            background: linear-gradient(135deg, #42b0a5, #348f85);
            box-shadow: 0 4px 20px rgba(58,158,148,0.35);
            transform: translateY(-1px);
        }
        .btn-primary:active {
            transform: translateY(0);
            box-shadow: 0 1px 6px rgba(58,158,148,0.2);
        }
        .btn-primary:disabled {
            background: #2a3039;
            color: var(--text-muted);
            box-shadow: none;
            cursor: not-allowed;
            transform: none;
        }
        .btn .spinner {
            display: none;
            width: 18px; height: 18px;
            border: 2px solid rgba(255,255,255,0.2);
            border-top-color: #fff;
            border-radius: 50%;
            animation: spin 0.7s linear infinite;
        }
        .btn:disabled .spinner { display: inline-block; }
        .btn:disabled .btn-text { display: none; }

        @keyframes spin { to { transform: rotate(360deg); } }

        /* ── Status ─────────────────────────────────── */
        .status {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 12px 16px;
            border-radius: var(--radius-sm);
            font-size: 0.88rem;
            font-weight: 500;
            margin-top: 16px;
            transition: all var(--transition);
        }
        .status:empty { display: none; }
        .status.success {
            background: rgba(92,184,120,0.08);
            border: 1px solid rgba(92,184,120,0.2);
            color: var(--green);
        }
        .status.error {
            background: rgba(212,100,92,0.08);
            border: 1px solid rgba(212,100,92,0.2);
            color: var(--red);
        }

        /* ── Result Image ───────────────────────────── */
        .result-image-wrap {
            position: relative;
            border-radius: var(--radius-md);
            overflow: hidden;
            background: #000;
        }
        .result-image-wrap img {
            display: block;
            width: 100%;
            height: auto;
        }
        .result-image-wrap::after {
            content: '';
            position: absolute;
            inset: 0;
            pointer-events: none;
            box-shadow: inset 0 0 80px rgba(0,0,0,0.3);
        }

        /* ── Table ──────────────────────────────────── */
        .table-wrap { overflow-x: auto; }
        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.88rem;
        }
        thead th {
            padding: 12px 16px;
            text-align: left;
            font-weight: 600;
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-secondary);
            background: var(--bg-elevated);
            border-bottom: 2px solid var(--border);
        }
        tbody td {
            padding: 12px 16px;
            border-bottom: 1px solid var(--border);
            color: var(--text-primary);
        }
        tbody tr { transition: background var(--transition); }
        tbody tr:hover { background: rgba(255,255,255,0.015); }
        .cell-value {
            font-family: var(--font-mono);
            font-weight: 500;
            font-size: 0.9rem;
        }
        .badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .badge-normal  { background: rgba(92,184,120,0.12);  color: var(--green); }
        .badge-mild    { background: rgba(212,145,98,0.12);  color: var(--amber); }
        .badge-moderate{ background: rgba(212,145,98,0.2);   color: #e0a870; }
        .badge-severe  { background: rgba(212,100,92,0.15);  color: var(--red); }

        /* ── Report ─────────────────────────────────── */
        .report-box {
            width: 100%;
            min-height: 560px;
            padding: 20px 24px;
            font-family: var(--font-body);
            font-size: 0.9rem;
            line-height: 1.9;
            color: var(--text-primary);
            background: var(--bg-input);
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            resize: vertical;
            white-space: pre-wrap;
            outline: none;
        }
        .report-box:focus {
            border-color: var(--border-focus);
        }

        /* ── Footer ─────────────────────────────────── */
        .footer {
            text-align: center;
            padding: 40px 24px;
            margin-top: 20px;
            border-top: 1px solid var(--border);
            color: var(--text-muted);
            font-size: 0.82rem;
            line-height: 2;
        }
        .footer hr {
            border: none;
            border-top: 1px solid var(--border);
            margin: 20px 0;
        }

        /* ── Fade-in animation ──────────────────────── */
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(16px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        .reveal {
            animation: fadeUp 0.5s cubic-bezier(0.4,0,0.2,1) both;
        }

        /* ── Lightbox glow for X-ray image ──────────── */
        .lightbox-glow {
            position: relative;
        }
        .lightbox-glow::before {
            content: '';
            position: absolute;
            inset: -20px;
            background: radial-gradient(ellipse at center, rgba(92,224,212,0.06) 0%, transparent 70%);
            pointer-events: none;
            z-index: -1;
        }

        /* ── Responsive ─────────────────────────────── */
        @media (max-width: 768px) {
            .header { padding: 32px 0 28px; }
            .header h1 { font-size: 1.6rem; }
            .form-row { grid-template-columns: 1fr; }
            .card { padding: 20px 18px; }
            .upload-zone { padding: 32px 16px; }
            .option-row { flex-direction: column; }
            .page { padding: 0 12px; }
            table { font-size: 0.78rem; }
            thead th, tbody td { padding: 8px 10px; }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
            }
        }

        /* ── Focus visible ──────────────────────────── */
        :focus-visible {
            outline: 2px solid var(--accent);
            outline-offset: 2px;
            border-radius: 2px;
        }
    </style>
</head>
<body>

    <!-- ── Header ──────────────────────────────────── -->
    <header class="header">
        <div class="page">
            <div class="header-icon">🦴</div>
            <h1>脊柱侧弯智能分析系统</h1>
            <p class="subtitle">YOLOv8-Pose · AI Medical Report · Cobb Angle</p>
        </div>
    </header>

    <!-- ── Main Content ────────────────────────────── -->
    <main class="page">

        <!-- Step 1+2: Upload & Patient Info -->
        <section class="card" id="inputCard">
            <div class="card-header">
                <span class="step-badge">1</span>
                <h2>上传 X 光图像 &amp; 患者信息</h2>
            </div>

            <!-- Upload Zone -->
            <div class="upload-zone" id="uploadZone">
                <div class="upload-icon">📤</div>
                <p class="upload-text">拖拽或点击此处上传脊柱 X 光片</p>
                <p class="upload-hint">支持 JPG、PNG、DICOM 格式</p>
                <input type="file" id="imageFile" accept="image/*">
                <img id="preview" class="preview-img" style="display:none;" alt="Preview">
            </div>

            <!-- Patient Info -->
            <div class="form-row" style="margin-top: 20px;">
                <div class="form-group">
                    <label for="patientName">姓名</label>
                    <input type="text" id="patientName" placeholder="例：张三">
                </div>
                <div class="form-group">
                    <label for="patientAge">年龄</label>
                    <input type="text" id="patientAge" placeholder="例：15 岁">
                </div>
                <div class="form-group">
                    <label for="patientGender">性别</label>
                    <select id="patientGender">
                        <option value="未知">未知</option>
                        <option value="男">男</option>
                        <option value="女">女</option>
                    </select>
                </div>
            </div>

            <!-- LLM Options -->
            <div class="option-row">
                <label class="radio-option">
                    <input type="radio" name="llm_type" value="deepseek" checked>
                    DeepSeek（文本模型，便捷快速）
                </label>
                <label class="radio-option">
                    <input type="radio" name="llm_type" value="doubao">
                    豆包（视觉模型，生成更详细的报告）
                </label>
            </div>
            <div style="margin-bottom: 4px;">
                <label class="checkbox-option" style="display: inline-flex;">
                    <input type="checkbox" id="useDeepseek" checked>
                    使用 AI 生成医学报告
                </label>
            </div>

            <!-- Submit -->
            <button class="btn btn-primary" id="analyzeBtn" onclick="analyzeImage()">
                <span class="btn-text">开始分析</span>
                <span class="spinner"></span>
            </button>

            <div class="status" id="resultStatus"></div>
        </section>

        <!-- Step 2: Results -->
        <section class="card reveal" id="resultCard" style="display:none;">
            <div class="card-header">
                <span class="step-badge">2</span>
                <h2>检测结果可视化</h2>
            </div>
            <div class="result-image-wrap lightbox-glow">
                <img id="resultImage" alt="Detection Result">
            </div>
        </section>

        <!-- Step 3: Parameters -->
        <section class="card reveal" id="paramCard" style="display:none;">
            <div class="card-header">
                <span class="step-badge">3</span>
                <h2>测量参数</h2>
            </div>
            <div class="table-wrap" id="paramTable"></div>
        </section>

        <!-- Step 4: Report -->
        <section class="card reveal" id="reportCard" style="display:none;">
            <div class="card-header">
                <span class="step-badge">4</span>
                <h2>AI 医学报告</h2>
            </div>
            <textarea class="report-box" id="report" readonly placeholder="分析完成后，AI 生成的医学报告将在此显示…"></textarea>
        </section>
    </main>

    <!-- ── Footer ──────────────────────────────────── -->
    <footer class="footer">
        <div class="page">
            <strong>⚠ 重要声明</strong>
            <p>本系统仅供教学、科研和辅助诊断使用，不可作为临床诊断的唯一依据。</p>
            <p>AI 生成的报告必须由执业医师审核确认。</p>
            <hr>
            <p>技术架构：YOLOv8-Pose · Flask · DeepSeek API</p>
        </div>
    </footer>

    <script>
        /* ── Image Preview ─────────────────────────── */
        const uploadZone = document.getElementById('uploadZone');
        const previewImg = document.getElementById('preview');
        const fileInput = document.getElementById('imageFile');
        const uploadIcon = uploadZone.querySelector('.upload-icon');
        const uploadText = uploadZone.querySelector('.upload-text');
        const uploadHint = uploadZone.querySelector('.upload-hint');

        fileInput.addEventListener('change', function() {
            const file = this.files[0];
            if (file) {
                const reader = new FileReader();
                reader.onload = function(e) {
                    previewImg.src = e.target.result;
                    previewImg.style.display = 'block';
                    uploadZone.classList.add('has-image');
                    uploadIcon.style.display = 'none';
                    uploadText.style.display = 'none';
                    uploadHint.textContent = '点击更换图像';
                };
                reader.readAsDataURL(file);
            }
        });

        /* ── Analysis ──────────────────────────────── */
        async function analyzeImage() {
            if (!fileInput.files[0]) {
                showStatus('请先上传 X 光图像', 'error');
                return;
            }

            const formData = new FormData();
            formData.append('image', fileInput.files[0]);
            formData.append('patient_name', document.getElementById('patientName').value);
            formData.append('patient_age', document.getElementById('patientAge').value);
            formData.append('patient_gender', document.getElementById('patientGender').value);
            formData.append('use_llm', document.getElementById('useDeepseek').checked);
            formData.append('llm_type', document.querySelector('input[name="llm_type"]:checked').value);

            const btn = document.getElementById('analyzeBtn');
            btn.disabled = true;
            clearStatus();

            try {
                const response = await fetch('/analyze', {
                    method: 'POST',
                    body: formData
                });

                const result = await response.json();

                if (result.success) {
                    /* Show result image */
                    const resultCard = document.getElementById('resultCard');
                    const resultImg = document.getElementById('resultImage');
                    resultImg.src = 'data:image/png;base64,' + result.detection_image;
                    resultCard.style.display = 'block';
                    resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

                    /* Show param table */
                    const paramCard = document.getElementById('paramCard');
                    document.getElementById('paramTable').innerHTML = result.param_table;
                    paramCard.style.display = 'block';

                    /* Show report */
                    const reportCard = document.getElementById('reportCard');
                    document.getElementById('report').value = result.report;
                    reportCard.style.display = 'block';

                    showStatus('✓ 分析完成', 'success');
                } else {
                    showStatus('✗ 分析失败：' + result.error, 'error');
                }
            } catch (error) {
                showStatus('✗ 请求失败：' + error.message, 'error');
            } finally {
                btn.disabled = false;
            }
        }

        function showStatus(msg, type) {
            const el = document.getElementById('resultStatus');
            el.textContent = msg;
            el.className = 'status ' + type;
        }
        function clearStatus() {
            const el = document.getElementById('resultStatus');
            el.textContent = '';
            el.className = 'status';
        }
    </script>
</body>
</html>
'''

# ── 初始化 ──────────────────────────────────────────────
def initialize():
    global detector, cobb_calc, curve_fitter, c7_calc, t1_calc, report_generator

    model_path = Path(__file__).parent / "results" / "models" / "spine_detection" / "weights" / "best.pt"

    print("正在初始化系统...")

    if model_path.exists():
        detector = SpineKeypointDetector(str(model_path))
        print("✓ 模型加载成功")
    else:
        print(f"⚠ 模型文件不存在: {model_path}")
        detector = None

    cobb_calc = CobbAngleCalculator()
    curve_fitter = SpineCurveFitter()
    c7_calc = C7PlumbLineCalculator()
    t1_calc = T1TiltCalculator()
    report_generator = None
    print("✓ 所有模块初始化完成")


# ── 路由 ────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/analyze', methods=['POST'])
@spine_limiter.limit
def analyze():
    if detector is None:
        return jsonify({'success': False, 'error': '模型未加载'})

    try:
        # ── 文件安全校验 ──────────────────────────
        image_file = request.files.get('image')
        file_error = FileValidator.validate_image(image_file)
        if file_error:
            return jsonify({'success': False, 'error': file_error}), 400

        patient_name = sanitize_input(request.form.get('patient_name', ''), max_length=50)
        patient_age = sanitize_input(request.form.get('patient_age', ''), max_length=20)
        patient_gender = request.form.get('patient_gender', '未知')
        use_llm = request.form.get('use_llm', 'false') == 'true'
        llm_type = request.form.get('llm_type', 'deepseek')

        if use_llm:
            if llm_type == 'deepseek':
                if not DEEPSEEK_API_KEY:
                    return jsonify({'success': False, 'error': 'DeepSeek API Key 未配置。请在 .env 文件中设置 DEEPSEEK_API_KEY。'})
                current_report_generator = SpineMedicalReportGenerator(
                    use_llm=True, llm_type='deepseek',
                    api_key=DEEPSEEK_API_KEY,
                    model_name=DEEPSEEK_MODEL
                )
            elif llm_type == 'doubao':
                if not DOUBAO_API_KEY:
                    return jsonify({'success': False, 'error': '豆包 API Key 未配置。请在 .env 文件中设置 DOUBAO_API_KEY。'})
                current_report_generator = SpineMedicalReportGenerator(
                    use_llm=True, llm_type='doubao',
                    api_key=DOUBAO_API_KEY,
                    model_name=DOUBAO_MODEL
                )
            else:
                current_report_generator = SpineMedicalReportGenerator(use_llm=False)
        else:
            current_report_generator = SpineMedicalReportGenerator(use_llm=False)

        image_bytes = image_file.read()

        # ── DICOM 支持 ─────────────────────────────
        is_dicom = DICOMLoader.is_dicom_bytes(image_bytes)
        dicom_metadata = None

        if is_dicom:
            try:
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix='.dcm') as tmp:
                    tmp.write(image_bytes)
                    tmp_dcm_path = tmp.name
                image, dicom_metadata = DICOMLoader.load(tmp_dcm_path)
                os.unlink(tmp_dcm_path)

                # 自动从 DICOM 元数据填充患者信息
                if dicom_metadata:
                    if not patient_name and dicom_metadata.get('patient_name'):
                        patient_name = dicom_metadata['patient_name']
                    if not patient_age and dicom_metadata.get('patient_age'):
                        patient_age = dicom_metadata['patient_age']
                    if patient_gender == '未知' and dicom_metadata.get('patient_sex'):
                        sex_map = {'M': '男', 'F': '女', 'O': '未知'}
                        patient_gender = sex_map.get(dicom_metadata['patient_sex'].upper(), '未知')

                logger.info(f'DICOM 文件已解析: {dicom_metadata}')
            except Exception as dcm_err:
                logger.warning(f'DICOM 解析失败，按普通图片处理: {dcm_err}')
                is_dicom = False

        if not is_dicom:
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        import tempfile
        import os
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            tmp_path = tmp.name
            cv2.imwrite(tmp_path, image)

        prediction = detector.predict(tmp_path, conf_threshold=0.3, iou_threshold=0.5)

        print("\n" + "=" * 70)
        print("检测结果调试信息:")
        print("=" * 70)
        print(f"检测状态: {prediction['detected']}")
        if prediction['detected']:
            detections = prediction['detections']
            print(f"检测到的椎体数量: {len(detections)}")
            print("\n椎体详情:")
            for det in detections:
                print(f"  {det['class_name']}: bbox={det['bbox'][:2]}, conf={det['confidence']:.3f}, keypoints shape={det['keypoints'].shape}")
        print("=" * 70 + "\n")

        original_image_path = tmp_path

        if not prediction['detected']:
            return jsonify({'success': False, 'error': '未检测到脊柱关键点'})

        vertebrae_data = convert_prediction_to_vertebrae_data(prediction)
        parameters = current_report_generator.collect_parameters(vertebrae_data)

        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        detection_vis = visualize_detection(image, prediction, parameters)
        detection_base64 = image_to_base64(detection_vis)

        param_table = generate_param_table(parameters)

        patient_info = None
        if patient_name or patient_age or patient_gender != '未知':
            patient_info = {
                'name': patient_name or '未提供',
                'age': patient_age or '未提供',
                'gender': patient_gender,
                'date': datetime.now().strftime('%Y年%m月%d日')
            }

        report = current_report_generator.generate_report(
            vertebrae_data, patient_info, image_path=original_image_path
        )

        # ── 生成 PDF 报告 ──────────────────────────
        pdf_base64 = None
        try:
            pdf_base64 = generate_pdf_report(
                patient_info=patient_info or {
                    'name': patient_name or '未提供',
                    'age': patient_age or '未提供',
                    'gender': patient_gender,
                    'date': datetime.now().strftime('%Y年%m月%d日')
                },
                parameters=parameters,
                report_text=report,
                detection_image_base64=detection_base64
            )
        except Exception as pdf_err:
            print(f'PDF 生成失败（不影响主流程）: {pdf_err}')

        os.unlink(original_image_path)

        # ── 持久化到数据库 ──────────────────────────
        try:
            # 查找或创建患者
            patient = None
            if patient_name:
                patient = Patient.query.filter_by(name=patient_name).first()
                if not patient:
                    patient = Patient(
                        name=patient_name,
                        age=patient_age or None,
                        gender=patient_gender
                    )
                    db.session.add(patient)
                    db.session.flush()

            if patient:
                detected_list = parameters.get('_detected_vertebrae', [])
                exam = Examination(
                    patient_id=patient.id,
                    thoracic_cobb=parameters.get('thoracic_cobb'),
                    lumbar_cobb=parameters.get('lumbar_cobb'),
                    c7_offset=parameters.get('c7_offset'),
                    t1_tilt=parameters.get('t1_tilt'),
                    detected_vertebrae_count=len(detected_list),
                    detected_vertebrae_list=json.dumps(detected_list, ensure_ascii=False),
                    report_text=report,
                    llm_type=llm_type if use_llm else 'template'
                )
                db.session.add(exam)
                db.session.commit()
        except Exception as db_err:
            print(f'数据库保存失败（不影响主流程）: {db_err}')

        return jsonify({
            'success': True,
            'detection_image': detection_base64,
            'param_table': param_table,
            'report': report,
            'pdf_base64': pdf_base64
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})


# ══════════════════════════════════════════════════════════
# 患者与检查记录管理 API
# ══════════════════════════════════════════════════════════

@app.route('/patients', methods=['GET'])
def list_patients():
    """获取患者列表"""
    patients = Patient.query.order_by(Patient.created_at.desc()).all()
    return jsonify({
        'patients': [p.to_dict() for p in patients]
    })


@app.route('/patients/<int:patient_id>', methods=['GET'])
def get_patient(patient_id):
    """获取患者详情及所有检查记录"""
    patient = Patient.query.get_or_404(patient_id)
    return jsonify({
        'patient': patient.to_dict(),
        'examinations': [e.to_dict() for e in patient.examinations]
    })


@app.route('/patients/<int:patient_id>/examinations', methods=['GET'])
def get_patient_examinations(patient_id):
    """获取患者的检查记录列表（支持前后对比）"""
    patient = Patient.query.get_or_404(patient_id)
    exams = (Examination.query
             .filter_by(patient_id=patient.id)
             .order_by(Examination.created_at.asc())
             .all())
    return jsonify({
        'patient_name': patient.name,
        'examinations': [e.to_dict() for e in exams]
    })


@app.route('/examinations/<int:exam_id>', methods=['GET'])
def get_examination(exam_id):
    """获取单次检查详情（含完整报告）"""
    exam = Examination.query.get_or_404(exam_id)
    return jsonify({
        'examination': exam.to_detail_dict()
    })


# ── 辅助函数 ────────────────────────────────────────────
def convert_prediction_to_vertebrae_data(prediction):
    if not prediction['detected']:
        return {}

    detections = prediction['detections']
    vertebrae_data = {}

    for det in detections:
        label = det['class_name']
        keypoints = det['keypoints']

        if len(keypoints) >= 4:
            kp1 = tuple(keypoints[0][:2])
            kp2 = tuple(keypoints[1][:2])
            kp3 = tuple(keypoints[2][:2])
            kp4 = tuple(keypoints[3][:2])

            center_x = (kp1[0] + kp2[0] + kp3[0] + kp4[0]) / 4
            center_y = (kp1[1] + kp2[1] + kp3[1] + kp4[1]) / 4

            vertebrae_data[label] = {
                'keypoints': {'kp1': kp1, 'kp2': kp2, 'kp3': kp3, 'kp4': kp4},
                'center': (center_x, center_y),
                'upper_endplate': ((kp1[0] + kp2[0]) / 2, (kp1[1] + kp2[1]) / 2),
                'lower_endplate': ((kp3[0] + kp4[0]) / 2, (kp3[1] + kp4[1]) / 2),
                'raw_points': [kp1, kp2, kp3, kp4],
                'confidence': det['confidence']
            }

    return vertebrae_data


def _setup_matplotlib_chinese():
    """配置 matplotlib 中文字体（兼容 Windows / Linux / macOS）"""
    import matplotlib
    import matplotlib.font_manager as fm

    # 清除字体缓存（避免旧缓存干扰）
    try:
        fm._load_fontmanager(try_read_cache=False)
    except Exception:
        pass

    # 按优先级尝试各平台可用的中文字体
    candidate_fonts = [
        # Linux（安装 google-noto-sans-cjk-fonts 后可用）
        'Noto Sans CJK SC', 'Noto Sans SC', 'WenQuanYi Micro Hei',
        'WenQuanYi Zen Hei', 'Droid Sans Fallback', 'AR PL UMing CN',
        # macOS
        'PingFang SC', 'Heiti SC', 'STHeiti',
        # Windows
        'Microsoft YaHei', 'SimHei', 'SimSun',
        # 通用后备
        'sans-serif',
    ]

    available = {f.name for f in fm.fontManager.ttflist}
    selected = None
    for name in candidate_fonts:
        if name in available:
            selected = name
            break

    if selected:
        matplotlib.rcParams['font.sans-serif'] = [selected] + candidate_fonts
        print(f"  Matplotlib 中文字体: {selected}")
    else:
        matplotlib.rcParams['font.sans-serif'] = candidate_fonts
        print("⚠ 未检测到中文字体，图表中文可能显示为方块")
        print("  服务器执行: dnf install -y google-noto-sans-cjk-fonts")
        print("  然后删除缓存: rm -rf ~/.cache/matplotlib/")

    matplotlib.rcParams['axes.unicode_minus'] = False


def visualize_detection(image, prediction, parameters):
    import matplotlib.pyplot as plt
    import matplotlib

    _setup_matplotlib_chinese()

    fig, ax = plt.subplots(1, 1, figsize=(10, 16))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    ax.imshow(image_rgb)

    if not prediction['detected']:
        ax.set_title("未检测到椎体", fontsize=14, weight='bold')
        ax.axis('off')
        fig.tight_layout()
        fig.canvas.draw()
        buf = fig.canvas.buffer_rgba()
        vis_image = np.asarray(buf)[:, :, :3]
        plt.close(fig)
        return vis_image

    detections = prediction['detections']
    colors = plt.cm.rainbow(np.linspace(0, 1, 18))

    centers = []
    for det in detections:
        cls_id = det['class_id']
        label = det['class_name']
        keypoints = det['keypoints']
        color = colors[cls_id]

        for i in range(len(keypoints)):
            kp = keypoints[i]
            x, y = kp[0], kp[1]
            ax.plot(x, y, 'o', color=color, markersize=8, alpha=0.8)

        if len(keypoints) >= 4:
            corners = keypoints[:, :2]
            for i in range(4):
                j = (i + 1) % 4
                ax.plot([corners[i, 0], corners[j, 0]],
                        [corners[i, 1], corners[j, 1]],
                        '-', color=color, linewidth=2, alpha=0.6)

            center_x = np.mean(corners[:, 0])
            center_y = np.mean(corners[:, 1])
            centers.append([center_x, center_y])

            ax.text(center_x + 10, center_y, f"{label}\n{det['confidence']:.2f}",
                    color=color, fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    if len(centers) > 1:
        centers = np.array(centers)
        ax.plot(centers[:, 0], centers[:, 1], 'b-', linewidth=2, alpha=0.5)

    ax.set_title(f"脊柱椎体检测结果 (检测到 {len(detections)} 个椎体)", fontsize=14, weight='bold')
    ax.axis('off')

    fig.tight_layout()
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    vis_image = np.asarray(buf)[:, :, :3]
    plt.close(fig)

    return vis_image


def image_to_base64(image):
    img = Image.fromarray(image.astype('uint8'))
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()


def generate_param_table(parameters):
    detected = parameters.get('_detected_vertebrae', [])
    html = '<table><thead><tr><th>参数名称</th><th>测量值</th><th>临床评估</th></tr></thead><tbody>'

    # ── 胸椎 Cobb 角 ──────────────────────────────────
    if parameters.get('thoracic_cobb') is not None:
        v = parameters['thoracic_cobb']
        if v < 10:
            assessment, cls = "正常范围", "badge-normal"
        elif v < 20:
            assessment, cls = "可疑侧弯，需观察", "badge-mild"
        elif v < 40:
            assessment, cls = "中度侧弯", "badge-moderate"
        else:
            assessment, cls = "重度侧弯", "badge-severe"
        html += f'<tr><td>胸椎 Cobb 角</td><td class="cell-value">{v:.2f}°</td><td><span class="badge {cls}">{assessment}</span></td></tr>'
    else:
        missing = [v for v in ['T5', 'T12'] if v not in detected]
        reason = f"未能计算（未检测到: {', '.join(missing)}）" if missing else "未能计算"
        html += f'<tr><td>胸椎 Cobb 角</td><td class="cell-value" style="color:var(--text-muted);">—</td><td><span style="color:var(--text-muted);font-size:0.8rem;">{reason}</span></td></tr>'

    # ── 腰椎 Cobb 角 ──────────────────────────────────
    if parameters.get('lumbar_cobb') is not None:
        v = parameters['lumbar_cobb']
        if v < 10:
            assessment, cls = "正常范围", "badge-normal"
        elif v < 20:
            assessment, cls = "可疑侧弯，需观察", "badge-mild"
        elif v < 40:
            assessment, cls = "中度侧弯", "badge-moderate"
        else:
            assessment, cls = "重度侧弯", "badge-severe"
        html += f'<tr><td>腰椎 Cobb 角</td><td class="cell-value">{v:.2f}°</td><td><span class="badge {cls}">{assessment}</span></td></tr>'
    else:
        missing = [v for v in ['T12', 'L4'] if v not in detected]
        reason = f"未能计算（未检测到: {', '.join(missing)}）" if missing else "未能计算"
        html += f'<tr><td>腰椎 Cobb 角</td><td class="cell-value" style="color:var(--text-muted);">—</td><td><span style="color:var(--text-muted);font-size:0.8rem;">{reason}</span></td></tr>'

    # ── C7 偏移 ───────────────────────────────────────
    if parameters.get('c7_offset') is not None:
        v = parameters['c7_offset']
        if v < 20:
            assessment, cls = "脊柱平衡良好", "badge-normal"
        elif v < 40:
            assessment, cls = "轻度失衡", "badge-mild"
        else:
            assessment, cls = "明显失衡", "badge-severe"
        html += f'<tr><td>C7 偏移</td><td class="cell-value">{v:.2f} 像素</td><td><span class="badge {cls}">{assessment}</span></td></tr>'
    else:
        missing = [v for v in ['C7', 'L5'] if v not in detected]
        if missing:
            reason = f"未能计算（未检测到: {', '.join(missing)}，X光片可能未完整拍摄脊柱两端）"
        else:
            reason = "未能计算"
        html += f'<tr><td>C7 偏移</td><td class="cell-value" style="color:var(--text-muted);">—</td><td><span style="color:var(--text-muted);font-size:0.8rem;">{reason}</span></td></tr>'

    # ── T1 倾斜角 ─────────────────────────────────────
    if parameters.get('t1_tilt') is not None:
        v = abs(parameters['t1_tilt'])
        direction = "左倾" if parameters['t1_tilt'] < 0 else "右倾"
        if v < 5:
            assessment, cls = "正常范围", "badge-normal"
        elif v < 10:
            assessment, cls = f"轻度倾斜 ({direction})", "badge-mild"
        else:
            assessment, cls = f"明显倾斜 ({direction})", "badge-severe"
        html += f'<tr><td>T1 倾斜角</td><td class="cell-value">{parameters["t1_tilt"]:.2f}°</td><td><span class="badge {cls}">{assessment}</span></td></tr>'
    else:
        if 'T1' not in detected:
            reason = "未能计算（未检测到: T1，X光片可能未完整拍摄脊柱顶端）"
        else:
            reason = "未能计算"
        html += f'<tr><td>T1 倾斜角</td><td class="cell-value" style="color:var(--text-muted);">—</td><td><span style="color:var(--text-muted);font-size:0.8rem;">{reason}</span></td></tr>'

    html += '</tbody></table>'
    return html


# ── 启动 ────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 70)
    print("脊柱侧弯智能分析系统 — Flask 版本")
    print("=" * 70)

    # 初始化数据库
    with app.app_context():
        db.create_all()
        print(f"✓ 数据库已初始化: {DB_PATH}")

    initialize()

    print("\n" + "=" * 70)
    print("✓ 系统启动成功")
    print("=" * 70)
    print("\n访问地址: http://0.0.0.0:5000")
    print("按 Ctrl+C 停止服务\n")
    print("=" * 70 + "\n")

    app.run(host='0.0.0.0', port=5000, debug=False)
