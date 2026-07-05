"""
Cobb 角计算模块单元测试
"""

import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cobb_angle import CobbAngleCalculator


def _make_vertebra(kp1, kp2, kp3, kp4):
    """构造椎体数据"""
    return {
        'keypoints': {
            'kp1': kp1, 'kp2': kp2, 'kp3': kp3, 'kp4': kp4
        }
    }


class TestCobbAngleCalculation:
    """Cobb 角计算测试"""

    def setup_method(self):
        self.calc = CobbAngleCalculator()

    def test_line_angle_horizontal(self):
        """水平线的角度应为 0°"""
        angle = self.calc.calculate_line_angle((0, 0), (100, 0))
        assert angle == pytest.approx(0.0, abs=0.01)

    def test_line_angle_vertical(self):
        """垂直线的角度应为 90°"""
        angle = self.calc.calculate_line_angle((0, 0), (0, 100))
        assert abs(angle) == pytest.approx(90.0, abs=0.01)

    def test_line_angle_45_degree(self):
        """45° 线的角度"""
        angle = self.calc.calculate_line_angle((0, 0), (100, 100))
        assert angle == pytest.approx(45.0, abs=0.01)

    def test_thoracic_cobb_normal_spine(self):
        """正常脊柱：T5 和 T12 终板接近平行 → Cobb 角接近 0"""
        data = {
            'T5': _make_vertebra((50, 100), (60, 100), (50, 110), (60, 110)),
            'T12': _make_vertebra((50, 300), (60, 300), (50, 310), (60, 310)),
        }
        result = self.calc.compute_thoracic_cobb(data)
        assert result is not None
        # 平行终板 → Cobb 角接近 0（角度符号依赖具体计算方式）
        assert abs(result) < 5.0

    def test_thoracic_cobb_missing_vertebra(self):
        """缺少 T5 或 T12 应返回 None"""
        data = {'T5': _make_vertebra((50, 100), (60, 100), (50, 110), (60, 110))}
        assert self.calc.compute_thoracic_cobb(data) is None

    def test_lumbar_cobb_normal_spine(self):
        """正常腰椎：T12 和 L4 终板接近平行"""
        data = {
            'T12': _make_vertebra((50, 300), (60, 300), (50, 310), (60, 310)),
            'L4': _make_vertebra((50, 450), (60, 450), (50, 460), (60, 460)),
        }
        result = self.calc.compute_lumbar_cobb(data)
        assert result is not None
        assert abs(result) < 5.0

    def test_lumbar_cobb_missing_vertebra(self):
        """缺少 T12 或 L4 应返回 None"""
        data = {'L4': _make_vertebra((50, 450), (60, 450), (50, 460), (60, 460))}
        assert self.calc.compute_lumbar_cobb(data) is None

    def test_scoliosis_curve(self):
        """模拟侧弯：倾斜的终板应产生非零 Cobb 角"""
        data = {
            'T5': _make_vertebra((50, 100), (70, 95), (50, 110), (70, 105)),
            'T12': _make_vertebra((40, 300), (60, 305), (40, 310), (60, 315)),
        }
        result = self.calc.compute_thoracic_cobb(data)
        assert result is not None
        # 终板有倾斜，Cobb 角不应为 0
        assert abs(result) > 0.1

    def test_compute_all_cobb_angles(self):
        """测试 compute_all_cobb_angles 返回完整结果"""
        data = {
            'T5': _make_vertebra((50, 100), (60, 100), (50, 110), (60, 110)),
            'T12': _make_vertebra((50, 300), (60, 300), (50, 310), (60, 310)),
            'L4': _make_vertebra((50, 450), (60, 450), (50, 460), (60, 460)),
        }
        result = self.calc.compute_all_cobb_angles(data)
        assert 'thoracic_cobb' in result
        assert 'lumbar_cobb' in result
        assert result['thoracic_cobb'] is not None
        assert result['lumbar_cobb'] is not None
