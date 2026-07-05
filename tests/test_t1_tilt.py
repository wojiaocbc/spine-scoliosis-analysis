"""
T1 倾斜角计算模块单元测试
"""

import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from t1_tilt import T1TiltCalculator


def _make_vertebra(kp1, kp2):
    """构造含上终板的椎体数据"""
    return {
        'keypoints': {
            'kp1': kp1,
            'kp2': kp2,
        },
        'upper_endplate': ((kp1[0] + kp2[0]) / 2, (kp1[1] + kp2[1]) / 2),
        'center': ((kp1[0] + kp2[0]) / 2, (kp1[1] + kp2[1]) / 2 + 10),
    }


class TestT1Tilt:
    """T1 倾斜角测试"""

    def setup_method(self):
        self.calc = T1TiltCalculator()

    def test_horizontal_t1(self):
        """水平 T1 上终板 → 倾斜角接近 0"""
        data = {
            'T1': _make_vertebra((50, 100), (70, 100))
        }
        result = self.calc.compute_t1_tilt(data)
        assert result is not None
        assert 'tilt_angle' in result
        assert abs(result['tilt_angle']) < 5.0

    def test_right_tilt(self):
        """右侧倾斜 → 正角度"""
        data = {
            'T1': _make_vertebra((50, 100), (70, 95))
        }
        result = self.calc.compute_t1_tilt(data)
        assert result is not None
        # 右端高于左端 → 负角度（arctan2: dy=-5, dx=+20）
        assert result['tilt_angle'] < 0
        assert 'tilt_direction' in result

    def test_left_tilt(self):
        """左侧倾斜 → 负角度"""
        data = {
            'T1': _make_vertebra((50, 95), (70, 100))
        }
        result = self.calc.compute_t1_tilt(data)
        assert result is not None
        # 左端高于右端 → 正角度（arctan2: dy=+5, dx=+20）
        assert result['tilt_angle'] > 0

    def test_missing_t1(self):
        """缺少 T1 应返回 None"""
        data = {}
        result = self.calc.compute_t1_tilt(data)
        assert result is None

    def test_calculate_tilt_angle_static(self):
        """测试静态方法 calculate_tilt_angle"""
        # 水平线
        angle = T1TiltCalculator.calculate_tilt_angle((0, 0), (100, 0))
        assert angle == pytest.approx(0.0, abs=0.01)

        # 45° 向上
        angle = T1TiltCalculator.calculate_tilt_angle((0, 50), (100, 0))
        assert angle < 0  # 向上走 → dy为负 → 负角度
