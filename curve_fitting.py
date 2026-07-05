"""
脊柱曲线拟合模块
功能：
1. 将C7到L5的椎体中心点拟合成曲线
2. 计算曲线上两个最大弯曲角及其位置
"""

import numpy as np
from scipy.interpolate import UnivariateSpline, CubicSpline
from scipy.optimize import minimize_scalar
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt


class SpineCurveFitter:
    """脊柱曲线拟合器"""

    # 18个椎体标签（从上到下）
    VERTEBRAE_LABELS = ['C7', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8',
                        'T9', 'T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5']

    def __init__(self, smoothing_factor: float = 0.0, spline_degree: int = 3):
        """
        初始化拟合器

        Args:
            smoothing_factor: 平滑因子（0表示插值，>0表示平滑）
            spline_degree: 样条曲线阶数（通常为3，即三次样条）
        """
        self.smoothing_factor = smoothing_factor
        self.spline_degree = spline_degree

    def extract_spine_points(self, vertebrae_data: Dict) -> Tuple[np.ndarray, List[str]]:
        """
        从椎体数据中提取中心点坐标

        Args:
            vertebrae_data: 椎体数据字典

        Returns:
            (points, labels): 点坐标数组 shape=(n, 2)，对应的标签列表
        """
        points = []
        labels = []

        for label in self.VERTEBRAE_LABELS:
            if label in vertebrae_data:
                center = vertebrae_data[label]['center']
                points.append(center)
                labels.append(label)

        return np.array(points), labels

    def fit_curve(self, points: np.ndarray) -> Tuple[UnivariateSpline, UnivariateSpline]:
        """
        拟合脊柱曲线

        Args:
            points: 椎体中心点坐标 shape=(n, 2) [[x1, y1], [x2, y2], ...]

        Returns:
            (spline_x, spline_y): 参数化样条曲线（x和y关于参数t的函数）
        """
        if len(points) < 4:
            raise ValueError("至少需要4个点才能拟合三次样条曲线")

        # 按y坐标排序（从上到下）
        sorted_indices = np.argsort(points[:, 1])
        points_sorted = points[sorted_indices]

        # 使用累积弧长作为参数
        distances = np.sqrt(np.sum(np.diff(points_sorted, axis=0) ** 2, axis=1))
        t = np.zeros(len(points_sorted))
        t[1:] = np.cumsum(distances)

        # 归一化参数到[0, 1]
        t = t / t[-1] if t[-1] > 0 else t

        # 拟合x和y关于t的样条曲线
        try:
            spline_x = UnivariateSpline(t, points_sorted[:, 0],
                                       s=self.smoothing_factor,
                                       k=min(self.spline_degree, len(t) - 1))
            spline_y = UnivariateSpline(t, points_sorted[:, 1],
                                       s=self.smoothing_factor,
                                       k=min(self.spline_degree, len(t) - 1))
        except Exception as e:
            print(f"样条拟合失败，使用线性插值: {e}")
            spline_x = UnivariateSpline(t, points_sorted[:, 0], s=0, k=1)
            spline_y = UnivariateSpline(t, points_sorted[:, 1], s=0, k=1)

        return spline_x, spline_y

    def compute_curvature(self, spline_x: UnivariateSpline,
                         spline_y: UnivariateSpline,
                         t: float) -> float:
        """
        计算曲线在参数t处的曲率

        曲率公式: κ = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)

        Args:
            spline_x: x关于t的样条函数
            spline_y: y关于t的样条函数
            t: 参数值

        Returns:
            曲率值
        """
        # 一阶导数
        dx = spline_x.derivative(1)(t)
        dy = spline_y.derivative(1)(t)

        # 二阶导数
        ddx = spline_x.derivative(2)(t)
        ddy = spline_y.derivative(2)(t)

        # 曲率公式
        numerator = abs(dx * ddy - dy * ddx)
        denominator = (dx ** 2 + dy ** 2) ** 1.5

        if denominator < 1e-10:
            return 0.0

        curvature = numerator / denominator
        return curvature

    def compute_angle_at_point(self, spline_x: UnivariateSpline,
                              spline_y: UnivariateSpline,
                              t: float) -> float:
        """
        计算曲线在参数t处的切线角度（相对于水平方向）

        Args:
            spline_x: x关于t的样条函数
            spline_y: y关于t的样条函数
            t: 参数值

        Returns:
            角度（度数）
        """
        dx = spline_x.derivative(1)(t)
        dy = spline_y.derivative(1)(t)

        angle_rad = np.arctan2(dy, dx)
        angle_deg = np.degrees(angle_rad)

        return angle_deg

    def find_max_curvature_points(self, spline_x: UnivariateSpline,
                                  spline_y: UnivariateSpline,
                                  n_samples: int = 100,
                                  n_peaks: int = 2) -> List[Dict]:
        """
        查找曲线上的最大曲率点（弯曲最大的位置）

        Args:
            spline_x: x关于t的样条函数
            spline_y: y关于t的样条函数
            n_samples: 采样点数
            n_peaks: 返回的峰值数量

        Returns:
            最大曲率点列表，每个元素包含：
            - 't': 参数值
            - 'position': (x, y) 坐标
            - 'curvature': 曲率值
            - 'angle': 切线角度
        """
        # 在[0, 1]上采样
        t_samples = np.linspace(0, 1, n_samples)
        curvatures = np.array([self.compute_curvature(spline_x, spline_y, t)
                              for t in t_samples])

        # 找到局部最大值
        from scipy.signal import find_peaks

        peaks, properties = find_peaks(curvatures, distance=10, prominence=0.001)

        if len(peaks) == 0:
            # 如果没有找到峰值，返回全局最大值
            max_idx = np.argmax(curvatures)
            peaks = [max_idx]

        # 按曲率值排序，取前n_peaks个
        sorted_peaks = sorted(peaks, key=lambda i: curvatures[i], reverse=True)
        selected_peaks = sorted_peaks[:n_peaks]

        # 提取峰值信息
        max_points = []
        for peak_idx in selected_peaks:
            t_peak = t_samples[peak_idx]
            x_peak = spline_x(t_peak)
            y_peak = spline_y(t_peak)
            curvature_peak = curvatures[peak_idx]
            angle_peak = self.compute_angle_at_point(spline_x, spline_y, t_peak)

            max_points.append({
                't': float(t_peak),
                'position': (float(x_peak), float(y_peak)),
                'curvature': float(curvature_peak),
                'angle': float(angle_peak)
            })

        # 按参数t排序（从上到下）
        max_points = sorted(max_points, key=lambda p: p['t'])

        return max_points

    def analyze_spine_curve(self, vertebrae_data: Dict) -> Dict:
        """
        分析脊柱曲线

        Args:
            vertebrae_data: 椎体数据字典

        Returns:
            分析结果字典，包含：
            - 'points': 原始点坐标
            - 'labels': 点标签
            - 'spline_x': x样条函数
            - 'spline_y': y样条函数
            - 'max_curvature_points': 最大曲率点列表
        """
        # 提取点
        points, labels = self.extract_spine_points(vertebrae_data)

        if len(points) < 4:
            return {
                'points': points,
                'labels': labels,
                'error': '点数不足，无法拟合曲线'
            }

        # 拟合曲线
        spline_x, spline_y = self.fit_curve(points)

        # 查找最大曲率点
        max_curv_points = self.find_max_curvature_points(spline_x, spline_y, n_peaks=2)

        return {
            'points': points,
            'labels': labels,
            'spline_x': spline_x,
            'spline_y': spline_y,
            'max_curvature_points': max_curv_points
        }

    def visualize_curve(self, analysis_result: Dict, output_path: Optional[str] = None):
        """
        可视化脊柱曲线和最大弯曲点

        Args:
            analysis_result: analyze_spine_curve的返回结果
            output_path: 输出路径（可选）
        """
        if 'error' in analysis_result:
            print(f"无法可视化: {analysis_result['error']}")
            return

        points = analysis_result['points']
        labels = analysis_result['labels']
        spline_x = analysis_result['spline_x']
        spline_y = analysis_result['spline_y']
        max_curv_points = analysis_result['max_curvature_points']

        # 生成曲线点
        t_curve = np.linspace(0, 1, 200)
        x_curve = spline_x(t_curve)
        y_curve = spline_y(t_curve)

        # 创建固定大小的图形
        _, ax = plt.subplots(figsize=(10, 14))

        # 绘制原始点
        ax.plot(points[:, 0], points[:, 1], 'o', markersize=8,
                label='Vertebrae Centers', color='blue', alpha=0.6)

        # 绘制拟合曲线
        ax.plot(x_curve, y_curve, 'g-', linewidth=2, label='Fitted Curve')

        # 绘制最大曲率点
        for i, point_info in enumerate(max_curv_points):
            pos = point_info['position']
            ax.plot(pos[0], pos[1], 'r*', markersize=15,
                    label=f"Max Curvature {i+1}" if i < 2 else "")
            ax.text(pos[0] + 20, pos[1],
                    f"Peak {i+1}\nκ={point_info['curvature']:.4f}\n∠={point_info['angle']:.1f}°",
                    fontsize=9, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

        # 标注椎体名称
        for point, label in zip(points, labels):
            ax.text(point[0] - 30, point[1], label, fontsize=8, color='blue')

        ax.invert_yaxis()  # 反转y轴（图像坐标系）
        ax.set_xlabel('X (pixels)')
        ax.set_ylabel('Y (pixels)')
        ax.set_title('Spine Curve Fitting & Max Curvature Points')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 自动调整布局，使用固定图形尺寸，避免图像过大
        plt.tight_layout()

        if output_path:
            # 使用固定DPI和尺寸，不使用bbox_inches='tight'避免尺寸计算问题
            plt.savefig(output_path, dpi=100)
            print(f"曲线可视化已保存: {output_path}")
        else:
            plt.show()

        plt.close()


def main():
    """在测试集推理结果上进行脊柱曲线拟合"""
    from pathlib import Path
    import json

    # 输出目录配置
    output_dir = Path(__file__).parent.parent / "results" / "parameters" / "curve_fitting"
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # 推理结果目录
    inference_dir = Path(__file__).parent.parent / "results" / "predictions" / "inference_results"
    labels_dir = inference_dir / "labels"

    print("=" * 70)
    print("脊柱曲线拟合")
    print("=" * 70)
    print(f"输出目录: {output_dir}")
    print(f"可视化目录: {vis_dir}")
    print(f"推理结果: {labels_dir}")
    print()

    # 检查推理结果
    if not labels_dir.exists():
        print("❌ 错误: 找不到推理结果")
        print(f"   路径: {labels_dir}")
        print("   请先运行: python inference.py")
        return

    # 获取标签文件
    label_files = list(labels_dir.glob("*.txt"))
    print(f"找到 {len(label_files)} 个标签文件")

    if len(label_files) == 0:
        print("❌ 没有可处理的标签文件")
        return

    print()

    # 创建拟合器
    fitter = SpineCurveFitter(smoothing_factor=0.0, spline_degree=3)

    # 存储结果
    all_results = []

    print("开始曲线拟合...")
    print("-" * 70)

    # 处理前3个样本作为示例
    for i, label_file in enumerate(label_files[:3], 1):
        print(f"\n样本 {i}: {label_file.name}")

        # 解析标签并提取椎体中心点
        vertebrae_data = parse_yolo_label_for_curve(label_file)

        if not vertebrae_data:
            print("  ⚠️  无法解析标签")
            continue

        # 曲线拟合和分析
        result = fitter.analyze_spine_curve(vertebrae_data)

        if 'error' in result:
            print(f"  ⚠️  错误: {result['error']}")
            continue

        print(f"  拟合点数: {len(result['points'])}")
        print(f"  最大曲率点数: {len(result['max_curvature_points'])}")

        # 显示两个最大弯曲角
        for j, point_info in enumerate(result['max_curvature_points'][:2], 1):
            print(f"    最大弯曲点 {j}:")
            print(f"      位置: ({point_info['position'][0]:.1f}, {point_info['position'][1]:.1f})")
            print(f"      曲率: {point_info['curvature']:.4f}")
            print(f"      弯曲角: {point_info['angle']:.2f}°")

        # 保存可视化
        output_path = vis_dir / f"curve_{label_file.stem}.png"
        fitter.visualize_curve(result, str(output_path))
        print(f"  ✓ 可视化已保存: {output_path.name}")

        # 保存结果
        result_data = {
            'filename': label_file.name,
            'num_points': len(result['points']),
            'max_curvature_points': [
                {
                    'position': p['position'],
                    'curvature': p['curvature'],
                    'angle': p['angle']
                }
                for p in result['max_curvature_points'][:2]
            ]
        }
        all_results.append(result_data)

    print()
    print("=" * 70)
    print("曲线拟合完成！")
    print("=" * 70)

    # 保存结果
    json_file = output_dir / "curve_fitting_results.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ 结果已保存: {json_file}")
    print(f"✓ 可视化已保存: {vis_dir}/")
    print("\n" + "=" * 70)


def parse_yolo_label_for_curve(label_file) -> dict:
    """解析YOLO标签提取椎体中心点用于曲线拟合"""
    from pathlib import Path

    if not isinstance(label_file, Path):
        label_file = Path(label_file)

    vertebrae_labels = ['C7', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8',
                       'T9', 'T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5']

    vertebrae_data = {}

    try:
        with open(label_file, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 13:
                continue

            class_id = int(parts[0])
            if class_id >= len(vertebrae_labels):
                continue

            vertebra_name = vertebrae_labels[class_id]

            # 提取4个关键点
            kp1_x, kp1_y = float(parts[5]), float(parts[6])
            kp2_x, kp2_y = float(parts[7]), float(parts[8])
            kp3_x, kp3_y = float(parts[9]), float(parts[10])
            kp4_x, kp4_y = float(parts[11]), float(parts[12])

            # 计算椎体中心点
            center_x = (kp1_x + kp2_x + kp3_x + kp4_x) / 4
            center_y = (kp1_y + kp2_y + kp3_y + kp4_y) / 4

            vertebrae_data[vertebra_name] = {
                'center': (center_x, center_y)
            }

    except Exception as e:
        print(f"  ⚠️  解析错误: {e}")
        return {}

    return vertebrae_data


if __name__ == "__main__":
    main()
