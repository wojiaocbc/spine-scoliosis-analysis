"""
脊柱侧弯智能分析系统 — 数据模型
使用 SQLAlchemy + SQLite 持久化患者信息与检查记录
"""

from datetime import datetime
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class Patient(db.Model):
    """患者表"""
    __tablename__ = 'patients'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    name = db.Column(db.String(80), nullable=False, index=True)
    age = db.Column(db.String(20))
    gender = db.Column(db.String(10), default='未知')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    examinations = db.relationship('Examination', back_populates='patient',
                                   cascade='all, delete-orphan',
                                   order_by='Examination.created_at.desc()')

    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'age': self.age,
            'gender': self.gender,
            'created_at': self.created_at.isoformat(),
            'examination_count': len(self.examinations)
        }


class Examination(db.Model):
    """检查记录表"""
    __tablename__ = 'examinations'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    patient_id = db.Column(db.Integer, db.ForeignKey('patients.id'),
                           nullable=False, index=True)

    # 测量参数（JSON 存储）
    thoracic_cobb = db.Column(db.Float)      # 胸椎 Cobb 角
    lumbar_cobb = db.Column(db.Float)         # 腰椎 Cobb 角
    c7_offset = db.Column(db.Float)           # C7 铅垂线偏移
    t1_tilt = db.Column(db.Float)             # T1 倾斜角

    # 检测详情
    detected_vertebrae_count = db.Column(db.Integer)     # 检测到的椎体数量
    detected_vertebrae_list = db.Column(db.Text)         # 检测到的椎体列表 (JSON)

    # 结果存储（base64 较大，存文件路径或按需查询）
    detection_image_path = db.Column(db.String(500))     # 检测结果图路径
    report_text = db.Column(db.Text)                     # AI 医学报告

    # 元数据
    llm_type = db.Column(db.String(20))                  # 'deepseek' | 'doubao' | 'template'
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    patient = db.relationship('Patient', back_populates='examinations')

    def to_dict(self):
        return {
            'id': self.id,
            'patient_id': self.patient_id,
            'thoracic_cobb': self.thoracic_cobb,
            'lumbar_cobb': self.lumbar_cobb,
            'c7_offset': self.c7_offset,
            't1_tilt': self.t1_tilt,
            'detected_vertebrae_count': self.detected_vertebrae_count,
            'llm_type': self.llm_type,
            'created_at': self.created_at.isoformat()
        }

    def to_detail_dict(self):
        """包含完整报告文本的详情"""
        d = self.to_dict()
        d['report_text'] = self.report_text
        return d
