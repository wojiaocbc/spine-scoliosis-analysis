"""
DICOM 医学影像加载器
使用 pydicom 解析 DICOM 格式文件，提取像素数据和患者元数据

支持：
- DICOM (.dcm) 文件读取
- 自动提取患者姓名、年龄、性别等标签
- 像素数据转为 numpy array 供模型推理
"""

import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path


class DICOMLoader:
    """DICOM 文件加载器"""

    # 常见 DICOM 标签映射
    TAG_MAP = {
        'PatientName':      (0x0010, 0x0010),
        'PatientID':        (0x0010, 0x0020),
        'PatientBirthDate': (0x0010, 0x0030),
        'PatientSex':       (0x0010, 0x0040),
        'PatientAge':       (0x0010, 0x1010),
        'StudyDate':        (0x0008, 0x0020),
        'StudyDescription': (0x0008, 0x1030),
        'Modality':         (0x0008, 0x0060),
        'BodyPartExamined': (0x0018, 0x0015),
        'InstitutionName':  (0x0008, 0x0080),
        'Manufacturer':     (0x0008, 0x0070),
    }

    @staticmethod
    def is_dicom(file_path: str) -> bool:
        """
        检查文件是否为 DICOM 格式

        通过检查文件头 128 字节偏移处是否有 "DICM" 魔数来判断。
        """
        try:
            with open(file_path, 'rb') as f:
                f.seek(128)
                magic = f.read(4)
                return magic == b'DICM'
        except Exception:
            return False

    @staticmethod
    def is_dicom_bytes(data: bytes) -> bool:
        """检查字节流是否为 DICOM 格式"""
        if len(data) < 132:
            return False
        return data[128:132] == b'DICM'

    @classmethod
    def extract_metadata(cls, dataset) -> Dict[str, str]:
        """
        从 pydicom Dataset 提取患者元数据

        Args:
            dataset: pydicom Dataset 对象

        Returns:
            包含患者信息的字典
        """
        metadata = {}

        def _safe_get(tag_tuple):
            """安全获取标签值，不存在时返回 None"""
            try:
                elem = dataset.get(tag_tuple)
                if elem is not None:
                    val = elem.value
                    if isinstance(val, bytes):
                        return val.decode('utf-8', errors='replace').strip()
                    return str(val).strip()
            except Exception:
                pass
            return None

        # 患者信息
        metadata['patient_name'] = _safe_get(cls.TAG_MAP['PatientName']) or ''
        metadata['patient_id'] = _safe_get(cls.TAG_MAP['PatientID']) or ''
        metadata['patient_sex'] = _safe_get(cls.TAG_MAP['PatientSex']) or ''
        metadata['patient_age'] = _safe_get(cls.TAG_MAP['PatientAge']) or ''

        # 出生日期 → 计算年龄
        birth_date = _safe_get(cls.TAG_MAP['PatientBirthDate'])
        if birth_date and not metadata['patient_age']:
            try:
                from datetime import datetime
                birth = datetime.strptime(birth_date[:8], '%Y%m%d')
                today = datetime.now()
                age = today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))
                metadata['patient_age'] = f'{age}岁'
            except Exception:
                pass

        # 检查信息
        metadata['study_date'] = _safe_get(cls.TAG_MAP['StudyDate']) or ''
        metadata['modality'] = _safe_get(cls.TAG_MAP['Modality']) or ''
        metadata['body_part'] = _safe_get(cls.TAG_MAP['BodyPartExamined']) or ''
        metadata['institution'] = _safe_get(cls.TAG_MAP['InstitutionName']) or ''

        return metadata

    @classmethod
    def load(cls, file_path: str) -> Tuple[np.ndarray, Dict[str, str]]:
        """
        加载 DICOM 文件，返回图像数组和元数据

        Args:
            file_path: DICOM 文件路径

        Returns:
            (image_array, metadata)
            - image_array: shape (H, W) 或 (H, W, 3) 的 numpy array (uint8)
            - metadata: 患者信息字典

        Raises:
            ImportError: pydicom 未安装
            ValueError: 文件不是有效的 DICOM 格式
        """
        try:
            import pydicom
        except ImportError:
            raise ImportError(
                'pydicom 未安装。请执行: pip install pydicom'
            )

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f'文件不存在: {file_path}')

        # 读取 DICOM
        try:
            dataset = pydicom.dcmread(str(path))
        except Exception as e:
            raise ValueError(f'无法读取 DICOM 文件: {e}')

        # 提取元数据
        metadata = cls.extract_metadata(dataset)

        # 提取像素数据
        try:
            pixel_array = dataset.pixel_array
        except Exception as e:
            raise ValueError(f'无法提取 DICOM 像素数据: {e}')

        # 像素值归一化到 0-255
        image = cls._normalize_pixels(pixel_array)

        return image, metadata

    @staticmethod
    def _normalize_pixels(pixel_array: np.ndarray) -> np.ndarray:
        """
        将 DICOM 像素值归一化到 0-255 范围

        DICOM 文件通常使用 12-16 bit 深度的像素值，
        需要缩放到 8-bit 以便 OpenCV/模型处理。
        """
        # 转为 float 避免溢出
        pixels = pixel_array.astype(np.float32)

        # 截断异常值（使用 0.5% 和 99.5% 百分位）
        if pixels.size > 100:
            low = np.percentile(pixels, 0.5)
            high = np.percentile(pixels, 99.5)
            if high > low:
                pixels = np.clip(pixels, low, high)

        # 归一化到 [0, 255]
        p_min, p_max = pixels.min(), pixels.max()
        if p_max > p_min:
            pixels = (pixels - p_min) / (p_max - p_min) * 255.0

        # 灰度图转为 3 通道（RGB）以兼容模型输入
        image_8bit = pixels.astype(np.uint8)

        if image_8bit.ndim == 2:
            # 单通道灰度 → 3 通道
            image_8bit = np.stack([image_8bit] * 3, axis=-1)
        elif image_8bit.ndim == 3 and image_8bit.shape[-1] == 1:
            image_8bit = np.repeat(image_8bit, 3, axis=-1)

        return image_8bit

    @classmethod
    def load_from_bytes(cls, data: bytes) -> Tuple[np.ndarray, Dict[str, str]]:
        """
        从字节流加载 DICOM（用于 Flask 上传）

        Args:
            data: DICOM 文件字节流

        Returns:
            (image_array, metadata)
        """
        import tempfile
        import os

        # 写入临时文件（pydicom 需要文件路径）
        with tempfile.NamedTemporaryFile(delete=False, suffix='.dcm') as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        try:
            return cls.load(tmp_path)
        finally:
            os.unlink(tmp_path)
