"""
C7铅垂线偏移计算模块
功能：
1. 计算C7铅垂线（C7PL）：从C7椎体中心向下作垂直线
2. 计算中骶垂线参考点（CSVL）：L5下终板中点
3. 测量C7PL与CSVL之间的水平距离
"""

import numpy as np
from typing import Dict, Tuple, Optional


class C7PlumbLineCalculator:
    """C7铅垂线偏移计算器"""

    def __init__(self):
        pass

    def compute_c7_plumb_line_offset(self, vertebrae_data: Dict) -> Optional[Dict]:
        """
        计算C7铅垂线偏移

        C7PL（C7 Plumb Line）：从C7椎体中心向下的垂直线
        CSVL（Central Sacral Vertical Line）：L5下终板中点作为参考点
        偏移量：C7PL与CSVL之间的水平距离

        Args:
            vertebrae_data: 椎体数据字典

        Returns:
            包含以下字段的字典：
            - 'c7_position': C7中心点坐标 (x, y)
            - 'csvl_position': CSVL参考点坐标 (x, y)（L5下终板中点）
            - 'offset': 水平偏移距离（像素）
            - 'offset_direction': 偏移方向（'left' 或 'right'）

            如果缺少必需数据，返回None
        """
        # 检查C7和L5是否存在
        if 'C7' not in vertebrae_data:
            print("警告: 缺失C7椎体数据")
            return None

        if 'L5' not in vertebrae_data:
            print("警告: 缺失L5椎体数据")
            return None

        c7_data = vertebrae_data['C7']
        l5_data = vertebrae_data['L5']

        # 获取C7中心点
        if 'center' not in c7_data:
            print("警告: C7缺失中心点数据")
            return None

        c7_position = c7_data['center']
        c7_x, c7_y = c7_position

        # 获取L5下终板中点作为CSVL
        if 'lower_endplate' not in l5_data:
            print("警告: L5缺失下终板数据")
            return None

        csvl_position = l5_data['lower_endplate']
        csvl_x, csvl_y = csvl_position

        # 计算水平偏移（C7PL是垂直线，所以只看x坐标差）
        offset = abs(c7_x - csvl_x)

        # 判断偏移方向
        if c7_x < csvl_x:
            direction = 'left'  # C7在CSVL左侧
        elif c7_x > csvl_x:
            direction = 'right'  # C7在CSVL右侧
        else:
            direction = 'centered'  # 完全对齐

        return {
            'c7_position': c7_position,
            'csvl_position': csvl_position,
            'offset': float(offset),
            'offset_direction': direction
        }

    def compute_balance_index(self, offset: float, image_width: int) -> float:
        """
        计算脊柱平衡指数（归一化的偏移量）

        Args:
            offset: 偏移距离（像素）
            image_width: 图像宽度（像素）

        Returns:
            平衡指数（0-1之间，0表示完全平衡，1表示严重失衡）
        """
        # 归一化到图像宽度
        normalized_offset = offset / image_width

        # 通常认为偏移小于图像宽度的5%是正常的
        balance_threshold = 0.05

        if normalized_offset < balance_threshold:
            return 0.0  # 平衡良好
        else:
            # 超过阈值后线性增长
            return min(1.0, (normalized_offset - balance_threshold) / 0.1)

    def interpret_offset(self, offset: float, direction: str, image_width: int) -> str:
        """
        解释偏移量的临床意义

        Args:
            offset: 偏移距离（像素）
            direction: 偏移方向
            image_width: 图像宽度

        Returns:
            临床解释字符串
        """
        normalized_offset = offset / image_width

        if normalized_offset < 0.02:
            severity = "正常"
            description = "脊柱平衡良好"
        elif normalized_offset < 0.05:
            severity = "轻度"
            description = f"轻度向{direction}侧偏移"
        elif normalized_offset < 0.10:
            severity = "中度"
            description = f"中度向{direction}侧偏移，可能存在平衡问题"
        else:
            severity = "重度"
            description = f"重度向{direction}侧偏移，存在明显平衡问题"

        return f"{severity}偏移 - {description}"


def main():
    """在测试集推理结果上计算C7偏移"""
    from pathlib import Path
    import json
    import csv

    # 输出目录配置
    output_dir = Path(__file__).parent.parent / "results" / "parameters" / "c7_offset"
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # 推理结果目录
    inference_dir = Path(__file__).parent.parent / "results" / "predictions" / "inference_results"
    labels_dir = inference_dir / "labels"

    print("=" * 70)
    print("C7铅垂线偏移计算")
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
    calculator = C7PlumbLineCalculator()

    # 存储结果
    all_results = []

    print("开始计算C7偏移...")
    print("-" * 70)

    # 处理前5个样本
    for i, label_file in enumerate(label_files[:5], 1):
        print(f"\n样本 {i}: {label_file.name}")

        # 解析标签
        vertebrae_data = parse_yolo_label_for_c7(label_file)

        if not vertebrae_data:
            print("  ⚠️  无法解析标签")
            continue

        # 计算C7偏移
        result = calculator.compute_c7_plumb_line_offset(vertebrae_data)

        if result is None:
            print("  ⚠️  无法计算（缺少C7或L5）")
            continue

        offset = result['offset']
        direction = result['offset_direction']
        c7_pos = result['c7_position']
        csvl_pos = result['csvl_position']

        print(f"  C7位置: ({c7_pos[0]:.3f}, {c7_pos[1]:.3f})")
        print(f"  CSVL位置: ({csvl_pos[0]:.3f}, {csvl_pos[1]:.3f})")
        print(f"  水平偏移: {offset:.3f}")
        print(f"  偏移方向: {direction}")

        # 保存结果
        result_data = {
            'filename': label_file.name,
            'offset': offset,
            'direction': direction,
            'c7_position': c7_pos,
            'csvl_position': csvl_pos
        }
        all_results.append(result_data)

    print()
    print("=" * 70)
    print("计算完成！")
    print("=" * 70)

    # 保存结果
    json_file = output_dir / "c7_offset_results.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ 结果已保存: {json_file}")

    # 保存CSV
    csv_file = output_dir / "c7_offset_summary.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Filename', 'Offset', 'Direction'])
        for r in all_results:
            writer.writerow([r['filename'], f"{r['offset']:.3f}", r['direction']])
    print(f"✓ CSV已保存: {csv_file}")

    # 统计
    if all_results:
        avg_offset = sum(r['offset'] for r in all_results) / len(all_results)
        print(f"\n平均偏移: {avg_offset:.3f} (n={len(all_results)})")

    print("\n" + "=" * 70)


def parse_yolo_label_for_c7(label_file) -> dict:
    """解析YOLO标签提取C7和L5数据"""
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

            # 只需要C7和L5
            if vertebra_name not in ['C7', 'L5']:
                continue

            # 提取4个关键点
            kp1_x, kp1_y = float(parts[5]), float(parts[6])
            kp2_x, kp2_y = float(parts[7]), float(parts[8])
            kp3_x, kp3_y = float(parts[9]), float(parts[10])
            kp4_x, kp4_y = float(parts[11]), float(parts[12])

            # 计算中心点和下终板中点
            center_x = (kp1_x + kp2_x + kp3_x + kp4_x) / 4
            center_y = (kp1_y + kp2_y + kp3_y + kp4_y) / 4
            lower_endplate_mid = ((kp3_x + kp4_x) / 2, (kp3_y + kp4_y) / 2)

            vertebrae_data[vertebra_name] = {
                'center': (center_x, center_y),
                'lower_endplate': lower_endplate_mid
            }

    except Exception as e:
        print(f"  ⚠️  解析错误: {e}")
        return {}

    return vertebrae_data


if __name__ == "__main__":
    main()
