"""
脊柱侧弯智能分析系统 — PDF 报告生成模块
使用 ReportLab 生成结构化医学诊断报告

功能：
- 中文支持的 PDF 输出
- 包含患者信息、检测结果图、测量参数表、AI 诊断报告
- 返回 base64 编码的 PDF 数据
"""

import io
import base64
import subprocess
import glob as glob_mod
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm, cm
from reportlab.lib.colors import HexColor, black, white, grey
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, HRFlowable
)
from reportlab.platypus.flowables import KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import os

# ── 中文字体发现 ──────────────────────────────────────────
_CHINESE_FONT_NAME = None
_CHINESE_BOLD_NAME = None


def _search_cjk_fonts():
    """
    搜索系统中可用的中文字体。
    优先级：fc-list > 常见路径扫描 > 无（回退警告）
    返回: [(字体路径, 是否为粗体), ...]
    """
    found = []

    # 方法1：fc-list 命令（最准确）
    try:
        result = subprocess.run(
            ['fc-list', ':lang=zh', '-f', '%{file}\n'],
            capture_output=True, text=True, timeout=5
        )
        for line in result.stdout.strip().split('\n'):
            line = line.strip()
            if line and os.path.exists(line):
                lower = line.lower()
                is_bold = any(kw in lower for kw in ['bold', '粗', 'heavy', 'black'])
                found.append((line, is_bold))
    except Exception:
        pass

    # 方法2：在常见字体目录中递归搜索
    if not found:
        search_roots = [
            '/usr/share/fonts',
            '/usr/local/share/fonts',
            '/usr/share/fonts/truetype',
            '/usr/share/fonts/opentype',
            '/System/Library/Fonts',
            'C:/Windows/Fonts',
        ]
        cjk_patterns = ['*noto*cjk*', '*wqy*', '*wenquan*', '*chinese*',
                        '*cjk*', '*msyh*', '*simhei*', '*simsun*',
                        '*pingfang*', '*heiti*', '*songti*', '*kai*',
                        '*droid*fallback*', '*arphic*', '*hans*']

        for root in search_roots:
            if not os.path.isdir(root):
                continue
            for pattern in cjk_patterns:
                for font_path in glob_mod.glob(
                    os.path.join(root, '**', pattern), recursive=True
                ):
                    if font_path.lower().endswith(('.ttf', '.ttc', '.otf')):
                        lower = os.path.basename(font_path).lower()
                        is_bold = any(kw in lower for kw in ['bold', '粗', 'heavy', 'black'])
                        found.append((font_path, is_bold))

    # 去重
    seen = set()
    unique = []
    for fp, bold in found:
        if fp not in seen:
            seen.add(fp)
            unique.append((fp, bold))

    return unique


def _register_fonts():
    """注册中文字体，返回 (常规字体名, 粗体字体名)"""
    global _CHINESE_FONT_NAME, _CHINESE_BOLD_NAME

    if _CHINESE_FONT_NAME:
        return _CHINESE_FONT_NAME, _CHINESE_BOLD_NAME or _CHINESE_FONT_NAME

    fonts = _search_cjk_fonts()

    if not fonts:
        # 无任何中文字体 → 回退到 Helvetica（中文会显示为方框）
        _CHINESE_FONT_NAME = 'Helvetica'
        _CHINESE_BOLD_NAME = 'Helvetica-Bold'
        print('⚠ PDF 报告: 未找到中文字体，中文将显示为方框。')
        print('  服务器安装中文字体: dnf install -y google-noto-sans-cjk-fonts')
        print('  然后删除缓存: rm -rf ~/.cache/matplotlib/')
        return _CHINESE_FONT_NAME, _CHINESE_BOLD_NAME

    # 分离常规体和粗体
    regular_fonts = [(p, b) for p, b in fonts if not b]
    bold_fonts = [(p, b) for p, b in fonts if b]

    # 优先选 Noto Sans CJK SC / WenQuanYi
    preferred = [p for p, _ in fonts if 'noto' in p.lower() and 'sc' in p.lower()]
    if not preferred:
        preferred = [p for p, _ in fonts if 'noto' in p.lower()]
    if not preferred:
        preferred = [p for p, _ in fonts if 'wqy' in p.lower() or 'wenquan' in p.lower()]
    if not preferred:
        preferred = [p for p, _ in regular_fonts] if regular_fonts else [p for p, _ in fonts]

    # 注册常规字体
    try:
        pdfmetrics.registerFont(TTFont('ChineseFont', preferred[0]))
        _CHINESE_FONT_NAME = 'ChineseFont'
        print(f'PDF 中文字体: {os.path.basename(preferred[0])}')
    except Exception as e:
        print(f'PDF 字体注册失败: {e}')
        _CHINESE_FONT_NAME = 'Helvetica'
        return _CHINESE_FONT_NAME, 'Helvetica-Bold'

    # 注册粗体
    bold_path = None
    for bp, _ in bold_fonts:
        try:
            pdfmetrics.registerFont(TTFont('ChineseFont-Bold', bp))
            _CHINESE_BOLD_NAME = 'ChineseFont-Bold'
            bold_path = bp
            break
        except Exception:
            continue

    if not _CHINESE_BOLD_NAME:
        _CHINESE_BOLD_NAME = _CHINESE_FONT_NAME  # 粗体回退到常规体

    return _CHINESE_FONT_NAME, _CHINESE_BOLD_NAME


# ── 颜色主题（与前端深色主题协调）─────────────────────────
ACCENT = HexColor('#3a9e94')
ACCENT_DARK = HexColor('#2d7d74')
TEXT_DARK = HexColor('#1a1a1a')
TEXT_MUTED = HexColor('#5a5a5a')
BORDER = HexColor('#e0e0e0')
BG_LIGHT = HexColor('#f7f8fa')
GREEN = HexColor('#5cb878')
RED = HexColor('#d4645c')
AMBER = HexColor('#d49162')


def _build_styles(font_name, bold_font_name):
    """构建段落样式"""
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name='ReportTitle',
        fontName=bold_font_name,
        fontSize=18,
        leading=26,
        alignment=TA_CENTER,
        textColor=TEXT_DARK,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name='ReportSubtitle',
        fontName=font_name,
        fontSize=10,
        leading=14,
        alignment=TA_CENTER,
        textColor=TEXT_MUTED,
        spaceAfter=16,
    ))
    styles.add(ParagraphStyle(
        name='SectionTitle',
        fontName=bold_font_name,
        fontSize=12,
        leading=18,
        textColor=ACCENT_DARK,
        spaceBefore=14,
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name='BodyCN',
        fontName=font_name,
        fontSize=10,
        leading=16,
        textColor=TEXT_DARK,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name='SmallCN',
        fontName=font_name,
        fontSize=8,
        leading=12,
        textColor=TEXT_MUTED,
    ))
    styles.add(ParagraphStyle(
        name='MonoSmall',
        fontName='Courier',
        fontSize=9,
        leading=13,
        textColor=TEXT_DARK,
    ))
    return styles


def generate_pdf_report(
    patient_info: dict,
    parameters: dict,
    report_text: str,
    detection_image_base64: str = None,
    param_table_html: str = None
) -> str:
    """
    生成 PDF 医学报告并返回 base64 字符串

    Args:
        patient_info: 患者信息 {'name', 'age', 'gender', 'date'}
        parameters: 测量参数
        report_text: AI 生成的医学报告文本
        detection_image_base64: 检测结果图 base64
        param_table_html: 参数表 HTML（用于提取数据）

    Returns:
        base64 编码的 PDF 数据
    """
    font_name, bold_font_name = _register_fonts()
    styles = _build_styles(font_name, bold_font_name)

    buf = io.BytesIO()

    # 页面设置
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title='脊柱侧弯影像学分析报告',
        author='脊柱侧弯智能分析系统',
    )

    story = []

    # ── 报告标题 ────────────────────────────────────────
    story.append(Paragraph('脊柱侧弯影像学分析报告', styles['ReportTitle']))
    story.append(Paragraph(
        f'生成时间：{datetime.now().strftime("%Y年%m月%d日 %H:%M")}  |  脊柱侧弯智能分析系统',
        styles['ReportSubtitle']
    ))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER))
    story.append(Spacer(1, 8 * mm))

    # ── 患者信息 ────────────────────────────────────────
    story.append(Paragraph('一、患者信息', styles['SectionTitle']))
    info_data = [
        ['姓名', patient_info.get('name', '未提供') if patient_info else '未提供',
         '年龄', patient_info.get('age', '未提供') if patient_info else '未提供'],
        ['性别', patient_info.get('gender', '未知') if patient_info else '未知',
         '检查日期', patient_info.get('date', datetime.now().strftime('%Y-%m-%d')) if patient_info else datetime.now().strftime('%Y-%m-%d')],
    ]
    info_table = Table(info_data, colWidths=[22*mm, 55*mm, 22*mm, 55*mm])
    info_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), font_name),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('FONTNAME', (0, 0), (0, -1), bold_font_name),
        ('FONTNAME', (2, 0), (2, -1), bold_font_name),
        ('TEXTCOLOR', (0, 0), (0, -1), TEXT_MUTED),
        ('TEXTCOLOR', (2, 0), (2, -1), TEXT_MUTED),
        ('BACKGROUND', (0, 0), (0, -1), BG_LIGHT),
        ('BACKGROUND', (2, 0), (2, -1), BG_LIGHT),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER),
        ('ROWBACKGROUNDS', (0, 0), (-1, -1), [white, BG_LIGHT]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 6 * mm))

    # ── 检测结果图 ──────────────────────────────────────
    if detection_image_base64:
        story.append(Paragraph('二、检测结果可视化', styles['SectionTitle']))
        try:
            img_data = base64.b64decode(detection_image_base64)
            img_buf = io.BytesIO(img_data)
            # 限制图片最大宽度
            img = Image(img_buf, width=150 * mm, height=120 * mm)
            img.hAlign = 'CENTER'
            story.append(img)
        except Exception as e:
            story.append(Paragraph(f'(未能加载检测图像: {e})', styles['SmallCN']))
        story.append(Spacer(1, 4 * mm))

    # ── 测量参数 ────────────────────────────────────────
    story.append(Paragraph('三、测量参数', styles['SectionTitle']))

    # 构建参数表
    param_rows = [['参数名称', '测量值', '临床评估']]

    # 胸椎 Cobb 角
    if parameters.get('thoracic_cobb') is not None:
        v = parameters['thoracic_cobb']
        if v < 10: assessment = '正常范围'
        elif v < 20: assessment = '可疑侧弯，需观察'
        elif v < 40: assessment = '中度侧弯'
        else: assessment = '重度侧弯'
        param_rows.append(['胸椎 Cobb 角 (T5-T12)', f'{v:.2f}°', assessment])
    else:
        param_rows.append(['胸椎 Cobb 角', '—', '未能计算'])

    # 腰椎 Cobb 角
    if parameters.get('lumbar_cobb') is not None:
        v = parameters['lumbar_cobb']
        if v < 10: assessment = '正常范围'
        elif v < 20: assessment = '可疑侧弯，需观察'
        elif v < 40: assessment = '中度侧弯'
        else: assessment = '重度侧弯'
        param_rows.append(['腰椎 Cobb 角 (T12-L4)', f'{v:.2f}°', assessment])
    else:
        param_rows.append(['腰椎 Cobb 角', '—', '未能计算'])

    # C7 偏移
    if parameters.get('c7_offset') is not None:
        v = parameters['c7_offset']
        if v < 20: assessment = '脊柱平衡良好'
        elif v < 40: assessment = '轻度失衡'
        else: assessment = '明显失衡'
        param_rows.append(['C7 铅垂线偏移', f'{v:.2f} 像素', assessment])
    else:
        param_rows.append(['C7 铅垂线偏移', '—', '未能计算'])

    # T1 倾斜
    if parameters.get('t1_tilt') is not None:
        v = abs(parameters['t1_tilt'])
        direction = '左倾' if parameters['t1_tilt'] < 0 else '右倾'
        if v < 5: assessment = '正常范围'
        elif v < 10: assessment = f'轻度倾斜 ({direction})'
        else: assessment = f'明显倾斜 ({direction})'
        param_rows.append(['T1 倾斜角', f'{parameters["t1_tilt"]:.2f}°', assessment])
    else:
        param_rows.append(['T1 倾斜角', '—', '未能计算'])

    param_table = Table(param_rows, colWidths=[60*mm, 40*mm, 54*mm])
    param_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), font_name),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('FONTNAME', (0, 0), (-1, 0), bold_font_name),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('BACKGROUND', (0, 0), (-1, 0), ACCENT),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, BG_LIGHT]),
        ('ALIGN', (1, 0), (1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(param_table)
    story.append(Spacer(1, 6 * mm))

    # ── AI 医学报告 ─────────────────────────────────────
    story.append(Paragraph('四、AI 医学诊断报告', styles['SectionTitle']))

    # 对报告文本分段处理
    for paragraph in report_text.split('\n'):
        paragraph = paragraph.strip()
        if not paragraph:
            story.append(Spacer(1, 3))
            continue
        # 清理不可见字符
        safe_text = paragraph.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        story.append(Paragraph(safe_text, styles['BodyCN']))

    story.append(Spacer(1, 8 * mm))

    # ── 免责声明 ────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(
        '⚠ <b>重要声明：</b>本报告由 AI 辅助生成，仅供教学、科研和辅助诊断使用，'
        '不可作为临床诊断的唯一依据。AI 生成的诊断建议必须由执业医师审核确认。',
        styles['SmallCN']
    ))
    story.append(Paragraph(
        f'报告生成系统：脊柱侧弯智能分析系统 (YOLOv8-Pose · Flask · DeepSeek API)',
        styles['SmallCN']
    ))

    # ── 构建 PDF ────────────────────────────────────────
    doc.build(story)
    pdf_bytes = buf.getvalue()
    buf.close()

    return base64.b64encode(pdf_bytes).decode('utf-8')
