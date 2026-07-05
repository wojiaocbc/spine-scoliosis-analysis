"""
Cobb角计算模块（修复版）
功能：计算胸椎和腰椎的Cobb角
- 胸Cobb角：T5上终板与T12下终板的夹角
- 腰Cobb角：T12上终板与L4下终板的夹角
"""

import numpy as np
from pathlib import Path
import json
import csv


class CobbAngleCalculator:
    """Cobb角计算器"""

    @staticmethod
    def calculate_line_angle(point1, point2):
        """
        计算直线与水平方向的夹角（度数）

        Args:
            point1: 直线上的第一个点 (x1, y1)
            point2: 直线上的第二个点 (x2, y2)

        Returns:
            角度（度数），范围[-90, 90]
        """
        x1, y1 = point1
        x2, y2 = point2

        # 计算斜率
        dx = x2 - x1
        dy = y2 - y1

        # 计算角度（弧度转度数）
        angle_rad = np.arctan2(dy, dx)
        angle_deg = np.degrees(angle_rad)

        return angle_deg

    def compute_thoracic_cobb(self, vertebrae_data):
        """
        计算胸椎Cobb角（T5上终板 与 T12下终板）

        Args:
            vertebrae_data: 椎体数据字典，包含关键点信息

        Returns:
            胸椎Cobb角（度数），如果数据缺失返回None
        """
        if 'T5' not in vertebrae_data or 'T12' not in vertebrae_data:
            return None

        t5_data = vertebrae_data['T5']
        t12_data = vertebrae_data['T12']

        # T5上终板：使用kp1和kp2
        if 'keypoints' not in t5_data:
            return None
        kp1 = t5_data['keypoints'].get('kp1')
        kp2 = t5_data['keypoints'].get('kp2')
        if not kp1 or not kp2:
            return None
        t5_angle = self.calculate_line_angle(kp1, kp2)

        # T12下终板：使用kp4和kp3（左下→右下）
        if 'keypoints' not in t12_data:
            return None
        kp3 = t12_data['keypoints'].get('kp3')
        kp4 = t12_data['keypoints'].get('kp4')
        if not kp3 or not kp4:
            return None
        t12_angle = self.calculate_line_angle(kp4, kp3)

        # 计算Cobb角
        cobb_angle = abs(t5_angle - t12_angle)
        return cobb_angle

    def compute_lumbar_cobb(self, vertebrae_data):
        """
        计算腰椎Cobb角（T12上终板 与 L4下终板）

        Args:
            vertebrae_data: 椎体数据字典，包含关键点信息

        Returns:
            腰椎Cobb角（度数），如果数据缺失返回None
        """
        if 'T12' not in vertebrae_data or 'L4' not in vertebrae_data:
            return None

        t12_data = vertebrae_data['T12']
        l4_data = vertebrae_data['L4']

        # T12上终板：使用kp1和kp2
        if 'keypoints' not in t12_data:
            return None
        kp1 = t12_data['keypoints'].get('kp1')
        kp2 = t12_data['keypoints'].get('kp2')
        if not kp1 or not kp2:
            return None
        t12_angle = self.calculate_line_angle(kp1, kp2)

        # L4下终板：使用kp4和kp3
        if 'keypoints' not in l4_data:
            return None
        kp3 = l4_data['keypoints'].get('kp3')
        kp4 = l4_data['keypoints'].get('kp4')
        if not kp3 or not kp4:
            return None
        l4_angle = self.calculate_line_angle(kp4, kp3)

        # 计算Cobb角
        cobb_angle = abs(t12_angle - l4_angle)
        return cobb_angle

    def compute_all_cobb_angles(self, vertebrae_data):
        """
        计算所有Cobb角

        Args:
            vertebrae_data: 椎体数据字典

        Returns:
            包含胸椎和腰椎Cobb角的字典
        """
        thoracic = self.compute_thoracic_cobb(vertebrae_data)
        lumbar = self.compute_lumbar_cobb(vertebrae_data)

        return {
            'thoracic_cobb': thoracic,
            'lumbar_cobb': lumbar
        }


def parse_yolo_label(label_file):
    """
    解析YOLO格式的标签文件，提取椎体数据

    Args:
        label_file: 标签文件路径

    Returns:
        椎体数据字典
    """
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

            # 解析关键点 (4个关键点，每个2维)
            kp1_x, kp1_y = float(parts[5]), float(parts[6])
            kp2_x, kp2_y = float(parts[7]), float(parts[8])
            kp3_x, kp3_y = float(parts[9]), float(parts[10])
            kp4_x, kp4_y = float(parts[11]), float(parts[12])

            # 计算终板中点
            upper_endplate = ((kp1_x + kp2_x) / 2, (kp1_y + kp2_y) / 2)
            lower_endplate = ((kp3_x + kp4_x) / 2, (kp3_y + kp4_y) / 2)

            vertebrae_data[vertebra_name] = {
                'upper_endplate': upper_endplate,
                'lower_endplate': lower_endplate,
                'keypoints': {
                    'kp1': (kp1_x, kp1_y),
                    'kp2': (kp2_x, kp2_y),
                    'kp3': (kp3_x, kp3_y),
                    'kp4': (kp4_x, kp4_y)
                }
            }

    except Exception as e:
        print(f"  ⚠️  解析错误: {e}")
        return {}

    return vertebrae_data


def main():
    """在测试集推理结果上计算Cobb角"""
    # 输出目录配置
    output_dir = Path(__file__).parent.parent / "results" / "parameters" / "cobb_angles"
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # 推理结果目录
    inference_dir = Path(__file__).parent.parent / "results" / "predictions" / "inference_results"
    labels_dir = inference_dir / "labels"

    print("=" * 70)
    print("Cobb角计算")
    print("=" * 70)
    print(f"输出目录: {output_dir}")
    print(f"可视化目录: {vis_dir}")
    print(f"推理结果: {labels_dir}")
    print()

    # 检查推理结果是否存在
    if not labels_dir.exists():
        print("❌ 错误: 找不到推理结果")
        print(f"   路径: {labels_dir}")
        print("   请先运行: python inference.py")
        return

    # 获取所有标签文件
    label_files = list(labels_dir.glob("*.txt"))
    print(f"找到 {len(label_files)} 个标签文件")

    if len(label_files) == 0:
        print("❌ 没有可处理的标签文件")
        return

    print()

    # 创建计算器
    calculator = CobbAngleCalculator()

    # 存储所有结果
    all_results = []

    # 处理每个标签文件
    print("开始计算Cobb角...")
    print("-" * 70)

    for i, label_file in enumerate(label_files[:10], 1):  # 处理前10个
        print(f"\n样本 {i}: {label_file.name}")

        # 解析YOLO标签文件
        vertebrae_data = parse_yolo_label(label_file)

        if not vertebrae_data:
            print("  ⚠️  无法解析标签文件")
            continue

        # 计算Cobb角
        cobb_angles = calculator.compute_all_cobb_angles(vertebrae_data)

        if cobb_angles['thoracic_cobb']:
            print(f"  胸椎Cobb角 (T5-T12): {cobb_angles['thoracic_cobb']:.2f}°")
        else:
            print("  胸椎Cobb角: 无法计算（缺少T5或T12）")

        if cobb_angles['lumbar_cobb']:
            print(f"  腰椎Cobb角 (T12-L4): {cobb_angles['lumbar_cobb']:.2f}°")
        else:
            print("  腰椎Cobb角: 无法计算（缺少T12或L4）")

        # 保存结果
        result = {
            'filename': label_file.name,
            'thoracic_cobb': cobb_angles['thoracic_cobb'],
            'lumbar_cobb': cobb_angles['lumbar_cobb']
        }
        all_results.append(result)

    print()
    print("=" * 70)
    print("计算完成！")
    print("=" * 70)

    # 保存结果为JSON
    json_file = output_dir / "cobb_angle_results.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ 结果已保存: {json_file}")

    # 保存为CSV
    csv_file = output_dir / "cobb_angle_summary.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'thoracic_cobb', 'lumbar_cobb'])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"✓ CSV已保存: {csv_file}")

    # 统计
    valid_thoracic = [r['thoracic_cobb'] for r in all_results if r['thoracic_cobb']]
    valid_lumbar = [r['lumbar_cobb'] for r in all_results if r['lumbar_cobb']]

    if valid_thoracic:
        avg_thoracic = sum(valid_thoracic) / len(valid_thoracic)
        print(f"\n平均胸椎Cobb角: {avg_thoracic:.2f}° (n={len(valid_thoracic)})")

    if valid_lumbar:
        avg_lumbar = sum(valid_lumbar) / len(valid_lumbar)
        print(f"平均腰椎Cobb角: {avg_lumbar:.2f}° (n={len(valid_lumbar)})")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
