"""
T1倾斜角计算模块
功能：计算T1椎体上终板与水平方向的夹角
"""

import numpy as np
from typing import Dict, Tuple, Optional


class T1TiltCalculator:
    """T1倾斜角计算器"""

    def __init__(self):
        pass

    @staticmethod
    def calculate_tilt_angle(point1: Tuple[float, float],
                           point2: Tuple[float, float]) -> float:
        """
        计算直线与水平方向（X轴）的夹角

        Args:
            point1: 直线上的第一个点 (x1, y1)
            point2: 直线上的第二个点 (x2, y2)

        Returns:
            角度（度数），范围[-90, 90]
            正值表示向上倾斜，负值表示向下倾斜
        """
        x1, y1 = point1
        x2, y2 = point2

        # 计算斜率
        dx = x2 - x1
        dy = y2 - y1

        # 计算角度（弧度）
        angle_rad = np.arctan2(dy, dx)

        # 转换为角度
        angle_deg = np.degrees(angle_rad)

        return angle_deg

    def compute_t1_tilt(self, vertebrae_data: Dict) -> Optional[Dict]:
        """
        计算T1倾斜角

        Args:
            vertebrae_data: 椎体数据字典

        Returns:
            包含以下字段的字典：
            - 't1_upper_endplate': T1上终板两个端点坐标
            - 'tilt_angle': 倾斜角度（度数）
            - 'tilt_direction': 倾斜方向描述

            如果缺少必需数据，返回None
        """
        # 检查T1是否存在
        if 'T1' not in vertebrae_data:
            print("警告: 缺失T1椎体数据")
            return None

        t1_data = vertebrae_data['T1']

        # 检查上终板数据
        if 'upper_endplate' not in t1_data:
            print("警告: T1缺失上终板数据")
            return None

        # 获取上终板的两个端点
        # 如果有原始多边形点，使用它们
        if 'raw_points' in t1_data and len(t1_data['raw_points']) >= 4:
            points = np.array(t1_data['raw_points'])
            # 按y坐标排序，取最上面的两个点
            sorted_indices = np.argsort(points[:, 1])
            upper_two_points = points[sorted_indices[:2]]

            # 按x坐标排序，确保从左到右
            upper_two_points = upper_two_points[np.argsort(upper_two_points[:, 0])]

            point1 = tuple(upper_two_points[0])
            point2 = tuple(upper_two_points[1])
        else:
            # 如果没有原始点，使用上终板中点并假设水平
            upper_endplate = t1_data['upper_endplate']
            print("警告: 无原始多边形点，使用近似计算")
            # 假设终板水平，构造两个点
            point1 = (upper_endplate[0] - 25, upper_endplate[1])
            point2 = (upper_endplate[0] + 25, upper_endplate[1])

        # 计算倾斜角
        tilt_angle = self.calculate_tilt_angle(point1, point2)

        # 判断倾斜方向
        if abs(tilt_angle) < 2:
            direction = "水平（正常）"
        elif tilt_angle > 0:
            direction = f"向上倾斜（左低右高）"
        else:
            direction = f"向下倾斜（左高右低）"

        return {
            't1_upper_endplate': (point1, point2),
            'tilt_angle': float(tilt_angle),
            'tilt_direction': direction
        }

    def interpret_tilt(self, tilt_angle: float) -> str:
        """
        解释T1倾斜角的临床意义

        Args:
            tilt_angle: 倾斜角度（度数）

        Returns:
            临床解释字符串
        """
        abs_angle = abs(tilt_angle)

        if abs_angle < 5:
            severity = "正常"
            description = "T1终板位置正常"
        elif abs_angle < 10:
            severity = "轻度"
            description = "轻度倾斜，可能存在轻微姿势问题"
        elif abs_angle < 20:
            severity = "中度"
            description = "中度倾斜，需要关注姿势和肌肉平衡"
        else:
            severity = "重度"
            description = "重度倾斜，可能存在显著的结构性问题"

        return f"{severity}倾斜 - {description}"


def main():
    """在测试集推理结果上计算T1倾斜角"""
    from pathlib import Path
    import json
    import csv

    # 输出目录配置
    output_dir = Path(__file__).parent.parent / "results" / "parameters" / "t1_tilt"
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # 推理结果目录
    inference_dir = Path(__file__).parent.parent / "results" / "predictions" / "inference_results"
    labels_dir = inference_dir / "labels"

    print("=" * 70)
    print("T1倾斜角计算")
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

    # 创建计算器
    calculator = T1TiltCalculator()

    # 存储结果
    all_results = []

    print("开始计算T1倾斜角...")
    print("-" * 70)

    # 处理前5个样本
    for i, label_file in enumerate(label_files[:5], 1):
        print(f"\n样本 {i}: {label_file.name}")

        # 解析标签
        vertebrae_data = parse_yolo_label_for_t1(label_file)

        if not vertebrae_data:
            print("  ⚠️  无法解析标签")
            continue

        # 计算T1倾斜角
        result = calculator.compute_t1_tilt(vertebrae_data)

        if result is None:
            print("  ⚠️  无法计算（缺少T1）")
            continue

        tilt_angle = result['tilt_angle']
        direction = result['tilt_direction']

        print(f"  T1倾斜角: {tilt_angle:.2f}°")
        print(f"  倾斜方向: {direction}")

        # 临床解释
        interpretation = calculator.interpret_tilt(tilt_angle)
        print(f"  临床解释: {interpretation}")

        # 保存结果
        result_data = {
            'filename': label_file.name,
            'tilt_angle': tilt_angle,
            'direction': direction,
            'interpretation': interpretation
        }
        all_results.append(result_data)

    print()
    print("=" * 70)
    print("计算完成！")
    print("=" * 70)

    # 保存结果
    json_file = output_dir / "t1_tilt_results.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ 结果已保存: {json_file}")

    # 保存CSV
    csv_file = output_dir / "t1_tilt_summary.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Filename', 'Tilt_Angle', 'Direction', 'Interpretation'])
        for r in all_results:
            writer.writerow([r['filename'], f"{r['tilt_angle']:.2f}", r['direction'], r['interpretation']])
    print(f"✓ CSV已保存: {csv_file}")

    # 统计
    if all_results:
        avg_tilt = sum(r['tilt_angle'] for r in all_results) / len(all_results)
        print(f"\n平均T1倾斜角: {avg_tilt:.2f}° (n={len(all_results)})")

    print("\n" + "=" * 70)


def parse_yolo_label_for_t1(label_file) -> dict:
    """解析YOLO标签提取T1数据"""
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

            # 只需要T1
            if vertebra_name != 'T1':
                continue

            # 提取4个关键点
            kp1_x, kp1_y = float(parts[5]), float(parts[6])
            kp2_x, kp2_y = float(parts[7]), float(parts[8])
            kp3_x, kp3_y = float(parts[9]), float(parts[10])
            kp4_x, kp4_y = float(parts[11]), float(parts[12])

            # T1上终板由kp1和kp2定义
            upper_endplate_mid = ((kp1_x + kp2_x) / 2, (kp1_y + kp2_y) / 2)

            vertebrae_data['T1'] = {
                'upper_endplate': upper_endplate_mid,
                'keypoints': {
                    'kp1': (kp1_x, kp1_y),
                    'kp2': (kp2_x, kp2_y)
                }
            }

    except Exception as e:
        print(f"  ⚠️  解析错误: {e}")
        return {}

    return vertebrae_data


if __name__ == "__main__":
    main()
