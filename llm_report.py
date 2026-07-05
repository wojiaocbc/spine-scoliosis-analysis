"""
LLM医学报告生成模块
功能：
1. 整合脊柱参数（Cobb角、曲线拟合、C7偏移、T1倾斜）
2. 使用DeepSeek API生成结构化医学报告
3. 支持模板化和DeepSeek生成两种模式
"""

import json
import os
from typing import Dict, Optional
from datetime import datetime


class SpineMedicalReportGenerator:
    """脊柱医学报告生成器"""

    def __init__(self, use_llm: bool = False, llm_type: str = "deepseek", api_key: Optional[str] = None, model_name: Optional[str] = None):
        """
        初始化报告生成器

        Args:
            use_llm: 是否使用LLM API生成报告（False则使用模板）
            llm_type: LLM类型 ("deepseek" 或 "doubao")
            api_key: API密钥
            model_name: 模型名称（如果不指定则使用默认值）
        """
        self.use_llm = use_llm
        self.llm_type = llm_type.lower()
        self.api_key = api_key
        self.llm_client = None

        # 设置默认模型名称
        if model_name is None:
            if self.llm_type == "deepseek":
                self.model_name = "deepseek-v4-pro"
            elif self.llm_type == "doubao":
                self.model_name = "doubao-seed-2-1-pro-260628"
            else:
                self.model_name = "deepseek-v4-pro"
        else:
            self.model_name = model_name

        if self.use_llm:
            if not self.api_key:
                print(f"警告: 未提供{self.llm_type.upper()} API密钥，将回退到模板模式")
                self.use_llm = False
            else:
                try:
                    if self.llm_type == "deepseek":
                        from openai import OpenAI
                        print(f"初始化DeepSeek客户端，模型: {self.model_name}")
                        self.llm_client = OpenAI(
                            api_key=self.api_key,
                            base_url="https://api.deepseek.com"
                        )
                        print("DeepSeek客户端初始化成功")
                    elif self.llm_type == "doubao":
                        from volcenginesdkarkruntime import Ark
                        print(f"初始化豆包视觉模型客户端，模型: {self.model_name}")
                        self.llm_client = Ark(
                            api_key=self.api_key,
                            base_url="https://ark.cn-beijing.volces.com/api/v3"
                        )
                        print("豆包客户端初始化成功")
                    else:
                        print(f"未知的LLM类型: {self.llm_type}")
                        self.use_llm = False

                except Exception as e:
                    print(f"{self.llm_type.upper()}客户端初始化失败: {e}")
                    print("将回退到模板模式")
                    self.use_llm = False

    def collect_parameters_from_results(self, inference_result_path: str) -> Dict:
        """
        从推理结果文件中收集脊柱参数

        Args:
            inference_result_path: 推理结果标签文件路径 (YOLO格式.txt文件)

        Returns:
            包含所有参数的字典
        """
        from pathlib import Path

        # 解析YOLO标签文件获取椎体数据
        vertebrae_data = self._parse_yolo_label(inference_result_path)

        # 使用现有方法收集参数
        return self.collect_parameters(vertebrae_data)

    def _parse_yolo_label(self, label_file: str) -> Dict:
        """
        解析YOLO标签文件提取椎体数据

        Args:
            label_file: 标签文件路径

        Returns:
            椎体数据字典
        """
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

                # 计算椎体中心点和终板
                center_x = (kp1_x + kp2_x + kp3_x + kp4_x) / 4
                center_y = (kp1_y + kp2_y + kp3_y + kp4_y) / 4

                # 计算上终板和下终板的中点
                upper_endplate_x = (kp1_x + kp2_x) / 2
                upper_endplate_y = (kp1_y + kp2_y) / 2
                lower_endplate_x = (kp3_x + kp4_x) / 2
                lower_endplate_y = (kp3_y + kp4_y) / 2

                vertebrae_data[vertebra_name] = {
                    'center': (center_x, center_y),
                    'upper_endplate': (upper_endplate_x, upper_endplate_y),
                    'lower_endplate': (lower_endplate_x, lower_endplate_y),
                    'keypoints': {
                        'kp1': (kp1_x, kp1_y),
                        'kp2': (kp2_x, kp2_y),
                        'kp3': (kp3_x, kp3_y),
                        'kp4': (kp4_x, kp4_y)
                    },
                    'raw_points': [
                        (kp1_x, kp1_y),
                        (kp2_x, kp2_y),
                        (kp3_x, kp3_y),
                        (kp4_x, kp4_y)
                    ]
                }

        except Exception as e:
            print(f"解析标签文件错误: {e}")
            return {}

        return vertebrae_data

    def collect_parameters(self, vertebrae_data: Dict) -> Dict:
        """
        收集所有脊柱参数

        Args:
            vertebrae_data: 椎体数据字典

        Returns:
            包含所有参数的字典
        """
        from cobb_angle import CobbAngleCalculator
        from curve_fitting import SpineCurveFitter
        from c7_pl_cspl import C7PlumbLineCalculator
        from t1_tilt import T1TiltCalculator

        parameters = {}

        # 1. Cobb角
        cobb_calc = CobbAngleCalculator()
        cobb_angles = cobb_calc.compute_all_cobb_angles(vertebrae_data)
        parameters['thoracic_cobb'] = cobb_angles.get('thoracic_cobb')
        parameters['lumbar_cobb'] = cobb_angles.get('lumbar_cobb')

        # 2. 脊柱曲线拟合（最大弯曲角）
        curve_fitter = SpineCurveFitter()
        curve_result = curve_fitter.analyze_spine_curve(vertebrae_data)

        if 'error' not in curve_result:
            max_curv_points = curve_result.get('max_curvature_points', [])
            parameters['max_curvature_1'] = max_curv_points[0] if len(max_curv_points) > 0 else None
            parameters['max_curvature_2'] = max_curv_points[1] if len(max_curv_points) > 1 else None
        else:
            parameters['max_curvature_1'] = None
            parameters['max_curvature_2'] = None

        # 3. C7铅垂线偏移
        c7_calc = C7PlumbLineCalculator()
        c7_result = c7_calc.compute_c7_plumb_line_offset(vertebrae_data)
        parameters['c7_offset'] = c7_result.get('offset') if c7_result else None
        parameters['c7_direction'] = c7_result.get('offset_direction') if c7_result else None

        # 4. T1倾斜角
        t1_calc = T1TiltCalculator()
        t1_result = t1_calc.compute_t1_tilt(vertebrae_data)
        parameters['t1_tilt'] = t1_result.get('tilt_angle') if t1_result else None
        parameters['t1_direction'] = t1_result.get('tilt_direction') if t1_result else None

        # 5. 记录已检测到的椎体（用于前端展示缺失原因）
        parameters['_detected_vertebrae'] = list(vertebrae_data.keys())

        return parameters

    def format_parameters_json(self, parameters: Dict) -> str:
        """
        将参数格式化为JSON字符串

        Args:
            parameters: 参数字典

        Returns:
            JSON格式的字符串
        """
        formatted = {
            "检查时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "脊柱参数测量": {
                "胸椎Cobb角": f"{parameters['thoracic_cobb']:.2f}°" if parameters['thoracic_cobb'] else "无法测量",
                "腰椎Cobb角": f"{parameters['lumbar_cobb']:.2f}°" if parameters['lumbar_cobb'] else "无法测量",
                "最大弯曲角1": {
                    "位置": parameters['max_curvature_1']['position'] if parameters['max_curvature_1'] else None,
                    "曲率": f"{parameters['max_curvature_1']['curvature']:.4f}" if parameters['max_curvature_1'] else None,
                    "角度": f"{parameters['max_curvature_1']['angle']:.2f}°" if parameters['max_curvature_1'] else None
                } if parameters['max_curvature_1'] else "无法测量",
                "最大弯曲角2": {
                    "位置": parameters['max_curvature_2']['position'] if parameters['max_curvature_2'] else None,
                    "曲率": f"{parameters['max_curvature_2']['curvature']:.4f}" if parameters['max_curvature_2'] else None,
                    "角度": f"{parameters['max_curvature_2']['angle']:.2f}°" if parameters['max_curvature_2'] else None
                } if parameters['max_curvature_2'] else "无法测量",
                "C7铅垂线偏移": f"{parameters['c7_offset']:.2f}像素 ({parameters['c7_direction']})" if parameters['c7_offset'] else "无法测量",
                "T1倾斜角": f"{parameters['t1_tilt']:.2f}° ({parameters['t1_direction']})" if parameters['t1_tilt'] else "无法测量"
            }
        }

        return json.dumps(formatted, ensure_ascii=False, indent=2)

    def generate_template_report(self, parameters: Dict, patient_info: Optional[Dict] = None) -> str:
        """
        使用模板生成医学报告

        Args:
            parameters: 脊柱参数字典
            patient_info: 患者信息（可选）

        Returns:
            医学报告文本
        """
        # 报告头部
        report = "╔" + "═" * 68 + "╗\n"
        report += "║" + " " * 20 + "脊柱侧弯影像学分析报告" + " " * 20 + "║\n"
        report += "╚" + "═" * 68 + "╝\n\n"

        # 患者信息
        if patient_info:
            report += "【患者信息】\n"
            report += f"  姓名：{patient_info.get('name', '未提供')}\n"
            report += f"  年龄：{patient_info.get('age', '未提供')}\n"
            report += f"  性别：{patient_info.get('gender', '未提供')}\n"
            report += f"  检查日期：{patient_info.get('date', datetime.now().strftime('%Y年%m月%d日'))}\n\n"
        else:
            report += "【检查信息】\n"
            report += f"  检查日期：{datetime.now().strftime('%Y年%m月%d日 %H:%M')}\n\n"

        # 测量数据
        report += "【测量数据】\n"

        # 1. Cobb角
        if parameters['thoracic_cobb']:
            report += f"  1. 胸椎Cobb角 (T5-T12)：{parameters['thoracic_cobb']:.2f}°\n"
            report += self._interpret_cobb(parameters['thoracic_cobb'], 'thoracic') + "\n"
        else:
            report += "  1. 胸椎Cobb角：无法测量（数据缺失）\n"

        if parameters['lumbar_cobb']:
            report += f"  2. 腰椎Cobb角 (T12-L4)：{parameters['lumbar_cobb']:.2f}°\n"
            report += self._interpret_cobb(parameters['lumbar_cobb'], 'lumbar') + "\n"
        else:
            report += "  2. 腰椎Cobb角：无法测量（数据缺失）\n"

        # 2. 最大弯曲角
        if parameters['max_curvature_1']:
            mc1 = parameters['max_curvature_1']
            report += f"  3. 最大弯曲点1：曲率={mc1['curvature']:.4f}，角度={mc1['angle']:.2f}°\n"

        if parameters['max_curvature_2']:
            mc2 = parameters['max_curvature_2']
            report += f"  4. 最大弯曲点2：曲率={mc2['curvature']:.4f}，角度={mc2['angle']:.2f}°\n"

        # 3. C7偏移
        if parameters['c7_offset']:
            report += f"  5. C7铅垂线偏移：{parameters['c7_offset']:.2f}像素（{parameters['c7_direction']}）\n"
            report += self._interpret_c7_offset(parameters['c7_offset']) + "\n"
        else:
            report += "  5. C7铅垂线偏移：无法测量（数据缺失）\n"

        # 4. T1倾斜
        if parameters['t1_tilt']:
            report += f"  6. T1倾斜角：{parameters['t1_tilt']:.2f}°（{parameters['t1_direction']}）\n"
            report += self._interpret_t1_tilt(parameters['t1_tilt']) + "\n"
        else:
            report += "  6. T1倾斜角：无法测量（数据缺失）\n"

        report += "\n"

        # 影像学诊断
        report += "【影像学诊断】\n"
        diagnosis = self._generate_diagnosis(parameters)
        report += diagnosis + "\n\n"

        # 临床建议
        report += "【临床建议】\n"
        recommendations = self._generate_recommendations(parameters)
        report += recommendations + "\n\n"

        # 报告尾部
        report += "─" * 70 + "\n"
        report += "备注：本报告由AI辅助生成，仅供临床参考。\n"
        report += "      最终诊断需由专业医师结合临床表现综合判断。\n"
        report += "─" * 70 + "\n"

        return report

    def _interpret_cobb(self, angle: float, region: str) -> str:
        """解释Cobb角的临床意义"""
        if angle < 10:
            return "     → 正常范围"
        elif angle < 20:
            return "     → 可疑侧弯，需观察"
        elif angle < 40:
            return "     → 中度侧弯"
        else:
            return "     → 重度侧弯"

    def _interpret_c7_offset(self, offset: float) -> str:
        """解释C7偏移的临床意义"""
        if offset < 20:
            return "     → 脊柱平衡良好"
        elif offset < 40:
            return "     → 轻度失衡"
        else:
            return "     → 明显失衡"

    def _interpret_t1_tilt(self, angle: float) -> str:
        """解释T1倾斜的临床意义"""
        abs_angle = abs(angle)
        if abs_angle < 5:
            return "     → 正常范围"
        elif abs_angle < 10:
            return "     → 轻度倾斜"
        else:
            return "     → 明显倾斜"

    def _generate_diagnosis(self, parameters: Dict) -> str:
        """生成诊断结论"""
        diagnosis_parts = []

        # 基于Cobb角判断（≥20度才诊断为侧弯）
        thoracic_cobb = parameters.get('thoracic_cobb')
        lumbar_cobb = parameters.get('lumbar_cobb')

        if thoracic_cobb and thoracic_cobb >= 20:
            if thoracic_cobb < 40:
                diagnosis_parts.append("中度胸椎侧弯")
            else:
                diagnosis_parts.append("重度胸椎侧弯")
        elif thoracic_cobb and 10 <= thoracic_cobb < 20:
            diagnosis_parts.append("可疑胸椎侧弯")

        if lumbar_cobb and lumbar_cobb >= 20:
            if lumbar_cobb < 40:
                diagnosis_parts.append("中度腰椎侧弯")
            else:
                diagnosis_parts.append("重度腰椎侧弯")
        elif lumbar_cobb and 10 <= lumbar_cobb < 20:
            diagnosis_parts.append("可疑腰椎侧弯")

        # 基于C7偏移判断平衡
        c7_offset = parameters.get('c7_offset')
        if c7_offset and c7_offset > 40:
            diagnosis_parts.append("脊柱矢状面失衡")

        if not diagnosis_parts:
            return "  脊柱形态基本正常，未见明显侧弯或失衡。"
        else:
            return "  " + "，".join(diagnosis_parts) + "。"

    def _generate_recommendations(self, parameters: Dict) -> str:
        """生成诊疗建议"""
        recommendations = []

        thoracic_cobb = parameters.get('thoracic_cobb', 0) or 0
        lumbar_cobb = parameters.get('lumbar_cobb', 0) or 0
        max_cobb = max(thoracic_cobb, lumbar_cobb)

        if max_cobb < 10:
            recommendations.append("  1. 脊柱形态正常，保持良好姿势，定期随访。")
        elif max_cobb < 20:
            recommendations.append("  1. Cobb角10-20度，需密切观察。")
            recommendations.append("  2. 建议进行物理治疗和姿势矫正训练。")
            recommendations.append("  3. 每6个月复查一次。")
        elif max_cobb < 40:
            recommendations.append("  1. 诊断为中度侧弯，建议专科门诊就诊，考虑支具治疗。")
            recommendations.append("  2. 配合物理治疗和康复训练。")
            recommendations.append("  3. 每3-4个月复查一次。")
        else:
            recommendations.append("  1. 诊断为重度侧弯，建议尽快专科门诊就诊，评估手术指征。")
            recommendations.append("  2. 密切随访，每1-2个月复查一次。")

        c7_offset = parameters.get('c7_offset', 0) or 0
        if c7_offset > 40:
            recommendations.append("  3. 注意脊柱平衡问题，加强核心肌群训练。")

        return "\n".join(recommendations)

    def generate_llm_report(self, parameters: Dict, patient_info: Optional[Dict] = None, template_report: Optional[str] = None, image_path: Optional[str] = None) -> str:
        """
        使用LLM API生成医学报告

        Args:
            parameters: 脊柱参数字典
            patient_info: 患者信息
            template_report: 模板生成的报告（用于参考）
            image_path: X光影像路径（仅豆包视觉模型需要）

        Returns:
            医学报告文本
        """
        if not self.llm_client:
            print("LLM客户端未初始化，回退到模板模式")
            return self.generate_template_report(parameters, patient_info)

        # 构建提示词
        prompt_text = self._build_llm_prompt(parameters, patient_info, template_report)

        try:
            print(f"正在调用{self.llm_type.upper()} API生成医学报告...")

            if self.llm_type == "deepseek":
                # DeepSeek: 纯文本模式，使用OpenAI格式
                response = self.llm_client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "你是一名专业的放射科医师，擅长脊柱侧弯的影像学分析和诊断。请根据提供的测量数据生成专业、准确的医学报告。"
                        },
                        {
                            "role": "user",
                            "content": prompt_text
                        }
                    ],
                    stream=False,
                    reasoning_effort="high",
                    extra_body={"thinking": {"type": "enabled"}}
                )
                report = response.choices[0].message.content
                print("DeepSeek API调用成功")

            elif self.llm_type == "doubao":
                # 豆包: 使用volcenginesdkarkruntime格式
                # 构建input内容
                content_items = []

                # 如果提供了图像，先添加图像
                if image_path and os.path.exists(image_path):
                    import base64

                    # 读取图像并编码为base64
                    with open(image_path, 'rb') as image_file:
                        image_data = base64.b64encode(image_file.read()).decode('utf-8')

                    content_items.append({
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{image_data}"
                    })
                    print(f"使用豆包视觉模式，已加载影像: {os.path.basename(image_path)}")
                else:
                    if image_path:
                        print(f"警告: 图像路径无效: {image_path}")
                    print("使用豆包纯文本模式")

                # 添加文本提示
                system_prompt = "你是一名专业的放射科医师，擅长脊柱侧弯的影像学分析和诊断。请结合X光影像和测量数据，生成专业、准确的医学报告。\n\n"
                content_items.append({
                    "type": "input_text",
                    "text": system_prompt + prompt_text
                })

                response = self.llm_client.responses.create(
                    model=self.model_name,
                    input=[
                        {
                            "role": "user",
                            "content": content_items
                        }
                    ]
                )

                # 提取豆包响应
                if hasattr(response, 'data') and hasattr(response.data, 'content'):
                    # 标准响应格式
                    report = response.data.content[0].text
                elif hasattr(response, 'output') and len(response.output) > 0:
                    # 另一种可能的响应格式
                    for item in response.output:
                        if hasattr(item, 'content') and len(item.content) > 0:
                            report = item.content[0].text
                            break
                    else:
                        report = str(response)
                else:
                    # 降级处理：将整个响应转为字符串
                    report = str(response)

                # 确保换行符正确
                report = report.replace('\\n', '\n')
                print("豆包API调用成功")
                print(f"报告预览（前100字符）：{report[:100]}")

            else:
                print(f"未知的LLM类型: {self.llm_type}")
                return self.generate_template_report(parameters, patient_info)

            return report

        except Exception as e:
            print(f"{self.llm_type.upper()} API调用失败: {e}")
            import traceback
            traceback.print_exc()
            print("回退到模板模式")
            return self.generate_template_report(parameters, patient_info)

    def _build_llm_prompt(self, parameters: Dict, patient_info: Optional[Dict], template_report: Optional[str]) -> str:
        """构建LLM提示词"""
        # 根据LLM类型调整提示词
        if self.llm_type == "doubao":
            prompt = "请结合脊柱X光影像和以下测量数据，生成一份专业的医学报告。\n\n"
        else:
            prompt = "请根据以下脊柱影像测量数据生成一份专业的医学报告。\n\n"

        # 患者信息
        if patient_info:
            prompt += "【患者信息】\n"
            prompt += f"姓名: {patient_info.get('name', '未提供')}\n"
            prompt += f"年龄: {patient_info.get('age', '未提供')}\n"
            prompt += f"性别: {patient_info.get('gender', '未提供')}\n"
            prompt += f"检查日期: {patient_info.get('date', datetime.now().strftime('%Y-%m-%d'))}\n\n"

        # 测量数据
        prompt += "【测量数据】\n"
        if parameters.get('thoracic_cobb'):
            prompt += f"胸椎Cobb角 (T5-T12): {parameters['thoracic_cobb']:.2f}°\n"
        else:
            prompt += "胸椎Cobb角: 无法测量\n"

        if parameters.get('lumbar_cobb'):
            prompt += f"腰椎Cobb角 (T12-L4): {parameters['lumbar_cobb']:.2f}°\n"
        else:
            prompt += "腰椎Cobb角: 无法测量\n"

        if parameters.get('c7_offset'):
            prompt += f"C7铅垂线偏移: {parameters['c7_offset']:.2f}像素 ({parameters['c7_direction']})\n"
        else:
            prompt += "C7铅垂线偏移: 无法测量\n"

        if parameters.get('t1_tilt'):
            prompt += f"T1倾斜角: {parameters['t1_tilt']:.2f}° ({parameters['t1_direction']})\n"
        else:
            prompt += "T1倾斜角: 无法测量\n"

        if parameters.get('max_curvature_1'):
            mc1 = parameters['max_curvature_1']
            prompt += f"最大弯曲点1: 曲率={mc1['curvature']:.4f}, 角度={mc1['angle']:.2f}°\n"

        if parameters.get('max_curvature_2'):
            mc2 = parameters['max_curvature_2']
            prompt += f"最大弯曲点2: 曲率={mc2['curvature']:.4f}, 角度={mc2['angle']:.2f}°\n"

        prompt += "\n"

        # 参考报告（如果提供）
        if template_report:
            prompt += "【参考报告模板】\n"
            prompt += template_report + "\n\n"

        # 要求
        prompt += "【报告要求】\n"
        if self.llm_type == "doubao":
            prompt += "1. 请仔细观察X光影像中的脊柱形态、椎体排列、侧弯程度\n"
            prompt += "2. 结合上述测量数据，分析脊柱侧弯的类型、严重程度和特点\n"
        else:
            prompt += "1. 根据上述测量数据，分析脊柱侧弯的类型、严重程度和特点\n"

        prompt += "2. 生成结构清晰、格式规范的医学报告，包含：\n"
        prompt += "   - 【测量数据总结】：列出关键测量值\n"
        if self.llm_type == "doubao":
            prompt += "   - 【影像学表现】：描述影像中观察到的脊柱形态特征\n"
        prompt += "   - 【影像学诊断】：基于数据给出明确诊断结论\n"
        prompt += "   - 【临床建议】：提供针对性的治疗和随访建议\n\n"

        prompt += "3. 诊断标准（重要）：\n"
        prompt += "   - Cobb角 <10°：正常范围\n"
        prompt += "   - Cobb角 10-20°：可疑侧弯，建议观察\n"
        prompt += "   - Cobb角 ≥20°：确诊脊柱侧弯（20-40°中度，>40°重度）\n"
        prompt += "   - C7偏移 <20像素：平衡良好；20-40像素：轻度失衡；>40像素：明显失衡\n"
        prompt += "   - T1倾斜 <5°：正常；5-10°：轻度倾斜；>10°：明显倾斜\n\n"

        prompt += "4. 格式要求：\n"
        prompt += "   - 使用【标题】标记各部分\n"
        prompt += "   - 每个部分之间用空行分隔\n"
        prompt += "   - 数据用数字序号列出（1. 2. 3.）\n"
        prompt += "   - 每条数据后换行\n"
        prompt += "   - 重要提示：请在每个段落后使用真实换行，不要只输出\\n字符\n"
        prompt += "   - 使用中文标点符号（：。，）\n"
        prompt += "   - 保持缩进对齐（使用2-4个空格）\n\n"

        prompt += "5. 注意事项：\n"
        prompt += "   - 诊断应基于客观数据，避免过度推测\n"
        prompt += "   - 建议应具体可行，符合临床实践\n"
        prompt += "   - 使用规范的医学术语\n\n"

        prompt += "6. 输出格式示例：\n"
        prompt += "╔════════════════════════════════════════╗\n"
        prompt += "║        脊柱侧弯影像学分析报告        ║\n"
        prompt += "╚════════════════════════════════════════╝\n\n"
        prompt += "【患者信息】\n"
        prompt += "  姓名：XXX\n"
        prompt += "  年龄：XX岁\n\n"
        prompt += "【测量数据总结】\n"
        prompt += "  1. 胸椎Cobb角：XX°\n"
        prompt += "     → 评估：XXX\n"
        prompt += "  2. 腰椎Cobb角：XX°\n"
        prompt += "     → 评估：XXX\n\n"
        prompt += "【影像学诊断】\n"
        prompt += "  诊断内容...\n\n"
        prompt += "【临床建议】\n"
        prompt += "  1. 具体建议...\n"
        prompt += "  2. 随访要求...\n\n"
        prompt += "请严格按照上述格式生成报告。\n"

        return prompt

    def generate_report(self, vertebrae_data: Dict, patient_info: Optional[Dict] = None, image_path: Optional[str] = None) -> str:
        """
        生成完整医学报告

        Args:
            vertebrae_data: 椎体数据字典
            patient_info: 患者信息（可选）
            image_path: X光影像路径（可选，仅豆包视觉模型使用）

        Returns:
            医学报告文本
        """
        # 收集参数
        parameters = self.collect_parameters(vertebrae_data)

        # 生成报告
        if self.use_llm:
            # 先生成模板报告作为参考
            template_report = self.generate_template_report(parameters, patient_info)
            # 使用LLM生成增强报告
            return self.generate_llm_report(parameters, patient_info, template_report, image_path)
        else:
            return self.generate_template_report(parameters, patient_info)


def main():
    """测试医学报告生成 - 使用测试集推理结果"""
    from pathlib import Path

    # 推理结果目录
    inference_dir = Path(__file__).parent.parent / "results" / "predictions" / "inference_results"
    labels_dir = inference_dir / "labels"

    print("=" * 70)
    print("医学报告生成测试")
    print("=" * 70)
    print(f"推理结果目录: {labels_dir}")
    print()

    # 检查推理结果
    if not labels_dir.exists():
        print("❌ 错误: 找不到推理结果")
        print(f"   路径: {labels_dir}")
        print("   请先运行: python inference.py")
        return

    # 获取标签文件
    label_files = list(labels_dir.glob("*.txt"))
    if len(label_files) == 0:
        print("❌ 没有可处理的标签文件")
        return

    print(f"找到 {len(label_files)} 个推理结果文件")
    print()

    # 创建报告生成器
    # ========== 配置DeepSeek API（从环境变量读取） ==========
    api_key = os.environ.get('DEEPSEEK_API_KEY', '')
    if not api_key:
        print("⚠ DEEPSEEK_API_KEY 环境变量未设置，将使用模板模式")
    generator = SpineMedicalReportGenerator(
        use_llm=bool(api_key),
        llm_type="deepseek",
        api_key=api_key,
        model_name=os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')
    )

    # 输出目录
    output_dir = Path(__file__).parent.parent / "results" / "medical_reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 对第一个样本生成报告
    label_file = label_files[0]
    print(f"处理样本: {label_file.name}")

    # 从推理结果收集参数
    parameters = generator.collect_parameters_from_results(str(label_file))

    # 模拟患者信息
    patient_info = {
        'name': '测试患者',
        'age': '15岁',
        'gender': '女',
        'date': '2026-06-30'
    }

    # 生成报告
    report = generator.generate_template_report(parameters, patient_info)

    print(report)

    # 保存报告
    report_path = output_dir / f"report_{label_file.stem}.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\n✓ 报告已保存至: {report_path}")
    print(f"✓ 输出目录: {output_dir}")
    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
