"""
轻量级 API 限流中间件（无需额外依赖）
使用内存字典实现 IP 级别的滑动窗口限流

注意：此实现适用于单进程 Flask 开发模式。
生产环境建议使用 Redis 或 Flask-Limiter。
"""

import time
import threading
from collections import defaultdict
from functools import wraps
from flask import request, jsonify

# ── 限流配置 ──────────────────────────────────────────────

class RateLimiter:
    """
    基于 IP 的滑动窗口速率限制器

    使用方式：
        limiter = RateLimiter(max_requests=20, window_seconds=60)

        @app.route('/api')
        @limiter.limit
        def my_route():
            ...
    """

    def __init__(self, max_requests: int = 20, window_seconds: int = 60):
        """
        Args:
            max_requests: 时间窗口内最大请求数
            window_seconds: 时间窗口大小（秒）
        """
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests = defaultdict(list)
        self._lock = threading.Lock()

    def _get_client_ip(self) -> str:
        """获取客户端 IP（支持代理）"""
        forwarded = request.headers.get('X-Forwarded-For')
        if forwarded:
            return forwarded.split(',')[0].strip()
        real_ip = request.headers.get('X-Real-IP')
        if real_ip:
            return real_ip.strip()
        return request.remote_addr or '127.0.0.1'

    def _cleanup_expired(self, ip: str, now: float):
        """清理过期的请求记录"""
        window_start = now - self.window_seconds
        self._requests[ip] = [t for t in self._requests[ip] if t > window_start]

    def _is_rate_limited(self, ip: str) -> bool:
        """检查是否被限流"""
        now = time.time()
        with self._lock:
            self._cleanup_expired(ip, now)
            self._requests[ip].append(now)
            return len(self._requests[ip]) > self.max_requests

    def limit(self, f):
        """装饰器：对 Flask 路由施加限流"""
        @wraps(f)
        def wrapper(*args, **kwargs):
            ip = self._get_client_ip()
            if self._is_rate_limited(ip):
                return jsonify({
                    'error': '请求太频繁，请稍后重试',
                    'code': 429,
                    'retry_after': self.window_seconds
                }), 429
            return f(*args, **kwargs)
        return wrapper


# ── 预配置的限流器实例 ────────────────────────────────────

# 柔释 AI 对话限流（较宽松）
roushi_limiter = RateLimiter(max_requests=20, window_seconds=60)

# 脊柱侧弯分析限流（较严格，推理消耗大）
spine_limiter = RateLimiter(max_requests=5, window_seconds=60)


# ── 文件上传安全校验 ──────────────────────────────────────

# 允许的文件扩展名
ALLOWED_IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png', 'dcm', 'dicom'}
ALLOWED_MIME_TYPES = {'image/jpeg', 'image/png', 'application/dicom',
                       'application/octet-stream'}  # DICOM 可能被识别为 octet-stream
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


class FileValidator:
    """文件上传校验器"""

    @staticmethod
    def validate_image(file) -> str | None:
        """
        校验上传的图片文件

        Args:
            file: Flask FileStorage 对象

        Returns:
            错误消息字符串，合法时返回 None
        """
        if not file or not file.filename:
            return '未选择文件'

        # 检查扩展名
        ext = file.filename.rsplit('.', -1)[-1].lower() if '.' in file.filename else ''
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            return f'不支持的文件格式: .{ext}，仅支持: {", ".join(ALLOWED_IMAGE_EXTENSIONS)}'

        # 检查文件大小
        file.seek(0, 2)  # 移动到文件末尾
        size = file.tell()
        file.seek(0)     # 重置指针
        if size > MAX_FILE_SIZE:
            return f'文件过大 ({size / 1024 / 1024:.1f} MB)，最大 {MAX_FILE_SIZE / 1024 / 1024:.0f} MB'

        if size == 0:
            return '文件为空'

        return None


def sanitize_input(text: str, max_length: int = 5000) -> str:
    """
    清洗用户输入：去首尾空白、限制长度、移除控制字符

    Args:
        text: 原始输入
        max_length: 最大允许长度

    Returns:
        清洗后的文本
    """
    if not text:
        return ''
    text = text.strip()[:max_length]
    # 移除除了换行和制表符外的控制字符
    return ''.join(c for c in text if c.isprintable() or c in '\n\t')
