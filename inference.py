"""
推理模块
功能：
1. 使用训练好的YOLOv8-pose模型进行关键点检测
2. 计算评估指标（PCK, NME）
3. 支持外部数据集输入
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from ultralytics import YOLO


class SpineKeypointDetector:
    """脊柱关键点检测器"""

    # 18个椎体标签
    VERTEBRAE_LABELS = ['C7', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8',
                        'T9', 'T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5']

    def __init__(self, model_path: str):
        """
        初始化检测器

        Args:
            model_path: 训练好的YOLOv8-pose模型权重路径
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        # 加载模型
        print(f"加载模型: {model_path}")
        self.model = YOLO(str(model_path))
        print("模型加载成功！")

    def predict(self, image_path: str, conf_threshold: float = 0.25, iou_threshold: float = 0.5) -> Dict:
        """
        对单张图像进行关键点检测

        Args:
            image_path: 图像路径
            conf_threshold: 置信度阈值
            iou_threshold: NMS的IOU阈值，用于过滤重复检测

        Returns:
            检测结果字典，包含：
            - 'detections': 检测到的椎体列表
            - 'detected': 是否检测到椎体
            - 'image_shape': (height, width)
        """
        # 读取图像
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")

        h, w = image.shape[:2]

        # 进行推理 - 使用更高的IOU阈值来减少重复检测
        results = self.model(image, conf=conf_threshold, iou=iou_threshold, verbose=False)

        # 提取结果 - 处理多个检测框（每个椎体是一个检测框）
        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            # 未检测到任何对象
            return {
                'keypoints': np.zeros((18, 3)),
                'boxes': [],
                'detections': [],
                'image_shape': (h, w),
                'detected': False
            }

        # 获取所有检测框和关键点
        boxes = result.boxes.xyxy.cpu().numpy()  # shape: (N, 4)
        confidences = result.boxes.conf.cpu().numpy()  # shape: (N,)
        classes = result.boxes.cls.cpu().numpy().astype(int)  # shape: (N,)
        keypoints = result.keypoints.data.cpu().numpy()  # shape: (N, 4, 2) or (N, 4, 3)

        # 构建每个椎体的检测结果
        detections = []
        for i in range(len(boxes)):
            cls_id = classes[i]
            if 0 <= cls_id < 18:  # 确保类别ID在有效范围内
                detections.append({
                    'class_id': cls_id,
                    'class_name': self.VERTEBRAE_LABELS[cls_id],
                    'bbox': boxes[i],
                    'confidence': float(confidences[i]),
                    'keypoints': keypoints[i]  # shape: (4, 2) or (4, 3)
                })

        # 对每个类别，只保留置信度最高的检测（去除同一椎体的重复检测）
        filtered_detections = {}
        for det in detections:
            cls_id = det['class_id']
            if cls_id not in filtered_detections or det['confidence'] > filtered_detections[cls_id]['confidence']:
                filtered_detections[cls_id] = det

        # 转换回列表并按类别ID排序（从C7到L5）
        final_detections = list(filtered_detections.values())
        final_detections.sort(key=lambda x: x['class_id'])

        return {
            'boxes': boxes,
            'detections': final_detections,
            'image_shape': (h, w),
            'detected': len(final_detections) > 0
        }

    def predict_batch(self, image_paths: List[str], conf_threshold: float = 0.25) -> List[Dict]:
        """
        批量预测

        Args:
            image_paths: 图像路径列表
            conf_threshold: 置信度阈值

        Returns:
            检测结果列表
        """
        results = []
        for img_path in image_paths:
            result = self.predict(img_path, conf_threshold)
            results.append(result)
        return results

    def visualize_prediction(self, image_path: str, prediction: Dict,
                           output_path: Optional[str] = None, show_labels: bool = True):
        """
        可视化预测结果

        Args:
            image_path: 图像路径
            prediction: 预测结果
            output_path: 输出路径（可选）
            show_labels: 是否显示标签
        """
        # 读取图像
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(10, 16))
        plt.imshow(image)

        if prediction['detected']:
            keypoints = prediction['keypoints']  # shape: (18, 3)

            # 绘制关键点
            colors = plt.cm.rainbow(np.linspace(0, 1, 18))

            for i, (label, color) in enumerate(zip(self.VERTEBRAE_LABELS, colors)):
                x, y, conf = keypoints[i]

                if conf > 0.1:  # 只绘制置信度较高的点
                    plt.plot(x, y, 'o', color=color, markersize=10, alpha=0.8)

                    if show_labels:
                        plt.text(x + 10, y, f"{label}\n({conf:.2f})",
                               color=color, fontsize=9,
                               bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

            # 绘制脊柱曲线（连接所有可见关键点）
            visible_points = keypoints[keypoints[:, 2] > 0.1][:, :2]
            if len(visible_points) > 1:
                plt.plot(visible_points[:, 0], visible_points[:, 1],
                        'b-', linewidth=2, alpha=0.5, label='Spine Curve')

            # 绘制bbox
            if prediction['bbox'] is not None:
                x1, y1, x2, y2 = prediction['bbox']
                rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                    linewidth=2, edgecolor='green',
                                    facecolor='none', linestyle='--')
                plt.gca().add_patch(rect)

            plt.title(f"Spine Keypoint Detection (Conf: {prediction['confidence']:.3f})")
        else:
            plt.title("No Detection")

        plt.axis('off')
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"可视化结果已保存: {output_path}")
        else:
            plt.show()

        plt.close()


class SpineKeypointEvaluator:
    """脊柱关键点评估器"""

    def __init__(self, detector: SpineKeypointDetector):
        """
        初始化评估器

        Args:
            detector: 关键点检测器
        """
        self.detector = detector

    def compute_pck(self, pred_keypoints: np.ndarray, gt_keypoints: np.ndarray,
                    threshold: float = 0.05, image_size: Tuple[int, int] = None) -> Dict:
        """
        计算PCK（Percentage of Correct Keypoints）

        Args:
            pred_keypoints: 预测关键点 (18, 3) [x, y, conf]
            gt_keypoints: 真值关键点 (18, 3) [x, y, visibility]
            threshold: 阈值（相对于图像对角线长度）
            image_size: 图像尺寸 (height, width)

        Returns:
            PCK字典，包含总体PCK和各关键点PCK
        """
        if image_size is None:
            # 使用默认尺寸
            diag = 1.0
        else:
            h, w = image_size
            diag = np.sqrt(h ** 2 + w ** 2)

        threshold_pixels = threshold * diag

        # 提取可见关键点
        valid_mask = (gt_keypoints[:, 2] > 0) & (pred_keypoints[:, 2] > 0)

        if valid_mask.sum() == 0:
            return {'pck': 0.0, 'per_keypoint': np.zeros(18)}

        # 计算欧式距离
        distances = np.linalg.norm(
            pred_keypoints[:, :2] - gt_keypoints[:, :2], axis=1
        )

        # 判断是否正确
        correct = (distances < threshold_pixels) & valid_mask

        # 计算PCK
        pck = correct.sum() / valid_mask.sum()
        per_keypoint_pck = np.where(valid_mask, correct.astype(float), np.nan)

        return {
            'pck': float(pck),
            'per_keypoint': per_keypoint_pck,
            'distances': distances,
            'valid_mask': valid_mask
        }

    def compute_nme(self, pred_keypoints: np.ndarray, gt_keypoints: np.ndarray,
                    normalization_factor: Optional[float] = None) -> Dict:
        """
        计算NME（Normalized Mean Error）

        Args:
            pred_keypoints: 预测关键点 (18, 3)
            gt_keypoints: 真值关键点 (18, 3)
            normalization_factor: 归一化因子（通常为关键点间距或图像尺寸）

        Returns:
            NME字典
        """
        # 提取可见关键点
        valid_mask = (gt_keypoints[:, 2] > 0) & (pred_keypoints[:, 2] > 0)

        if valid_mask.sum() == 0:
            return {'nme': float('inf'), 'per_keypoint': np.full(18, float('inf'))}

        # 计算欧式距离
        distances = np.linalg.norm(
            pred_keypoints[:, :2] - gt_keypoints[:, :2], axis=1
        )

        # 归一化因子
        if normalization_factor is None:
            # 使用关键点间距作为归一化因子
            valid_gt = gt_keypoints[valid_mask][:, :2]
            if len(valid_gt) > 1:
                normalization_factor = np.linalg.norm(valid_gt[-1] - valid_gt[0])
            else:
                normalization_factor = 1.0

        # 计算NME
        normalized_distances = distances / normalization_factor
        nme = normalized_distances[valid_mask].mean()

        per_keypoint_nme = np.where(valid_mask, normalized_distances, np.nan)

        return {
            'nme': float(nme),
            'per_keypoint': per_keypoint_nme,
            'normalization_factor': normalization_factor
        }

    def evaluate_dataset(self, annotations: List[Dict], output_dir: str = None) -> Dict:
        """
        在数据集上评估模型

        Args:
            annotations: 标注数据列表（来自data_loader）
            output_dir: 输出目录（保存可视化结果）

        Returns:
            评估结果字典
        """
        from data_loader import SpineDataLoader

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        all_pck = []
        all_nme = []
        loader = SpineDataLoader("")  # 只需要标签定义

        print(f"\n开始评估 {len(annotations)} 个样本...")

        for i, ann in enumerate(annotations):
            # 查找图像文件
            json_path = Path(ann['json_path'])
            json_dir = json_path.parent
            image_name = ann['image_path']

            possible_paths = [
                json_dir / image_name,
                json_dir / Path(image_name).name,
                json_dir / (json_path.stem + '.jpg'),
            ]

            img_path = None
            for p in possible_paths:
                if p.exists():
                    img_path = p
                    break

            if img_path is None:
                print(f"跳过（找不到图像）: {image_name}")
                continue

            # 预测
            prediction = self.detector.predict(str(img_path))

            # 转换真值为数组格式
            gt_keypoints = np.zeros((18, 3))
            for j, label in enumerate(loader.VERTEBRAE_LABELS):
                if label in ann['vertebrae']:
                    cx, cy = ann['vertebrae'][label]['center']
                    gt_keypoints[j] = [cx, cy, 1.0]

            # 计算指标
            pck_result = self.compute_pck(
                prediction['keypoints'], gt_keypoints,
                threshold=0.05, image_size=prediction['image_shape']
            )
            nme_result = self.compute_nme(prediction['keypoints'], gt_keypoints)

            all_pck.append(pck_result['pck'])
            all_nme.append(nme_result['nme'])

            # 可视化（可选）
            if output_dir and i < 10:  # 只保存前10个
                vis_path = output_dir / f"eval_{i:03d}.png"
                self.detector.visualize_prediction(str(img_path), prediction, str(vis_path))

            if (i + 1) % 10 == 0:
                print(f"  已评估: {i + 1}/{len(annotations)}")

        # 汇总结果
        avg_pck = np.mean(all_pck) if all_pck else 0.0
        avg_nme = np.mean(all_nme) if all_nme else float('inf')

        results = {
            'avg_pck': avg_pck,
            'avg_nme': avg_nme,
            'all_pck': all_pck,
            'all_nme': all_nme,
            'n_samples': len(annotations)
        }

        print(f"\n评估完成！")
        print(f"  平均PCK@0.05: {avg_pck:.4f}")
        print(f"  平均NME: {avg_nme:.4f}")

        return results


def main():
    """主评估流程 - 在测试集上推理"""
    from pathlib import Path
    from ultralytics import YOLO

    # 配置路径
    # 模型路径（训练完成后的模型位置）
    model_path = Path(r"P:\student_task\traning_visual19\project_code_20260629\results\models\spine_detection\weights\best.pt")

    # 测试集路径
    test_images_dir = Path(r"P:\student_task\traning_visual19\data\images\test")
    test_labels_dir = Path(r"P:\student_task\traning_visual19\data\labels\test")

    # 输出目录（统一保存到 results/predictions/inference_results/）
    output_dir = Path(__file__).parent.parent / "results" / "predictions" / "inference_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("测试集推理和评估")
    print("=" * 70)
    print(f"模型路径: {model_path}")
    print(f"测试图像: {test_images_dir}")
    print(f"测试标签: {test_labels_dir}")
    print(f"输出目录: {output_dir}")
    print()

    # 检查模型是否存在
    if not model_path.exists():
        print(f"❌ 错误: 模型文件不存在")
        print(f"   路径: {model_path}")
        print("   请先完成训练: python train_yolo_pose.py")
        return

    # 检查测试集是否存在
    if not test_images_dir.exists():
        print(f"❌ 错误: 测试图像目录不存在")
        print(f"   路径: {test_images_dir}")
        return

    # 统计测试集
    test_images = list(test_images_dir.glob("*.jpg"))
    test_labels = list(test_labels_dir.glob("*.txt")) if test_labels_dir.exists() else []

    print(f"测试集统计:")
    print(f"  图像数量: {len(test_images)}")
    print(f"  标签数量: {len(test_labels)}")
    print()

    if len(test_images) == 0:
        print("❌ 错误: 测试集没有图像")
        return

    # 加载模型
    print("加载模型...")
    model = YOLO(str(model_path))
    print("✓ 模型加载成功")
    print()

    # 在测试集上推理
    print("开始推理...")
    print("-" * 70)

    results = model.predict(
        source=str(test_images_dir),
        save=True,              # 保存可视化结果
        save_txt=True,          # 保存预测标签
        save_conf=True,         # 保存置信度
        conf=0.25,              # 置信度阈值
        iou=0.45,               # NMS IOU阈值
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True
    )

    print()
    print("=" * 70)
    print("推理完成！")
    print("=" * 70)
    print(f"\n✓ 推理了 {len(results)} 张图像")
    print(f"✓ 结果保存到: {output_dir}")
    print(f"\n输出内容:")
    print(f"  - 可视化图像: {output_dir}/*.jpg")
    print(f"  - 预测标签: {output_dir}/labels/*.txt")

    # 统计检测结果
    total_detections = 0
    for result in results:
        if result.boxes is not None:
            total_detections += len(result.boxes)

    avg_detections = total_detections / len(results) if results else 0
    print(f"\n检测统计:")
    print(f"  总检测数: {total_detections}")
    print(f"  平均每张图: {avg_detections:.2f}")

    # 生成简单的报告
    report_path = output_dir / "inference_summary.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("测试集推理报告\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"模型: {model_path}\n")
        f.write(f"测试集: {test_images_dir}\n")
        f.write(f"图像数量: {len(test_images)}\n")
        f.write(f"总检测数: {total_detections}\n")
        f.write(f"平均检测数: {avg_detections:.2f}\n")
        f.write(f"\n输出目录: {output_dir}\n")

    print(f"\n✓ 报告已保存: {report_path}")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
