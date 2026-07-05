"""
C7 铅垂线偏移计算模块单元测试
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from c7_pl_cspl import C7PlumbLineCalculator


def _make_vertebra(center_x, center_y, lower_endplate_x=None, lower_endplate_y=None):
    """构造椎体数据"""
    if lower_endplate_x is None:
        lower_endplate_x = center_x
    if lower_endplate_y is None:
        lower_endplate_y = center_y + 10

    return {
        'center': (center_x, center_y),
        'lower_endplate': (lower_endplate_x, lower_endplate_y),
        'upper_endplate': (center_x, center_y - 10),
        'keypoints': {
            'kp1': (center_x - 5, center_y - 10),
            'kp2': (center_x + 5, center_y - 10),
            'kp3': (center_x - 5, center_y + 10),
            'kp4': (center_x + 5, center_y + 10),
        }
    }


class TestC7PlumbLine:
    """C7 铅垂线偏移测试"""

    def setup_method(self):
        self.calc = C7PlumbLineCalculator()

    def test_missing_c7(self):
        """缺少 C7 应返回 None"""
        data = {'L5': _make_vertebra(100, 500)}
        result = self.calc.compute_c7_plumb_line_offset(data)
        assert result is None

    def test_missing_l5(self):
        """缺少 L5 应返回 None"""
        data = {'C7': _make_vertebra(100, 50)}
        result = self.calc.compute_c7_plumb_line_offset(data)
        assert result is None

    def test_aligned_spine(self):
        """C7 和 L5 垂直对齐 → 偏移接近 0"""
        data = {
            'C7': _make_vertebra(100, 50),
            'L5': _make_vertebra(100, 500),
        }
        result = self.calc.compute_c7_plumb_line_offset(data)
        assert result is not None
        assert 'offset' in result
        assert result['offset'] == pytest.approx(0.0, abs=5.0)

    def test_positive_offset(self):
        """C7 在 L5 右侧 → 正偏移"""
        data = {
            'C7': _make_vertebra(150, 50),
            'L5': _make_vertebra(100, 500),
        }
        result = self.calc.compute_c7_plumb_line_offset(data)
        assert result is not None
        assert result['offset'] > 10

    def test_negative_offset(self):
        """C7 在 L5 左侧 → 负偏移（或 left 方向）"""
        data = {
            'C7': _make_vertebra(50, 50),
            'L5': _make_vertebra(100, 500),
        }
        result = self.calc.compute_c7_plumb_line_offset(data)
        assert result is not None
        assert result['offset'] > 10  # 偏移量应为正数
        assert 'offset_direction' in result
