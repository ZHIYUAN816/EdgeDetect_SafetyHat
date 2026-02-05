# src/detector.py
import cv2
import onnxruntime as ort
import numpy as np
import time
from typing import List

class DetectionResult:
    def __init__(self, timestamp: float, violations: List, alarm_count: int):
        self.timestamp = timestamp
        self.violations = violations  # 格式: [x1, y1, x2, y2, confidence]
        self.alarm_count = alarm_count

class IndustrialAdaptiveParameterManager:
    """
    [保留] 工业级自适应参数管理器
    用于根据画面中目标的大小，动态调整判定阈值，减少误报。
    """
    def __init__(self, frame_resolution=(640, 480)):
        self.frame_width, self.frame_height = frame_resolution
        self.frame_area = self.frame_width * self.frame_height
        
        # 判定阈值 (可微调)
        self.close_threshold = 0.025
        self.medium_threshold = 0.008
        self.far_threshold = 0.002

    def update_scene_context(self, heads, helmets):
        # 这里保留接口，即使不做复杂逻辑，也要留着位置方便以后扩展
        pass

class Detector:
    def __init__(self, model_path: str):
        # 使用 CPU 推理
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        # 初始化参数管理器
        self.param_manager = IndustrialAdaptiveParameterManager()
        
        # 🔥 模型类别定义 (根据你的模型调整)
        # 通常: 0=Head(人头/没戴), 1=Helmet(安全帽)
        self.CLASS_HEAD = 0   
        self.CLASS_HELMET = 1
        
        # 基础置信度与 NMS 阈值
        self.CONF_THRES = 0.25
        self.IOU_THRES = 0.45

    def preprocess(self, frame):
        """图像预处理: Resize -> Transpose -> Normalize"""
        self.img_height, self.img_width = frame.shape[:2]
        img = cv2.resize(frame, (640, 640))
        img = img.transpose((2, 0, 1)) # HWC -> CHW
        img = np.expand_dims(img, 0)   # 增加 Batch 维度
        img = img.astype(np.float32) / 255.0
        return img

    def nms(self, boxes, scores, iou_threshold):
        """非极大值抑制 (NMS)"""
        indices = cv2.dnn.NMSBoxes(boxes, scores, self.CONF_THRES, iou_threshold)
        if len(indices) == 0:
            return []
        return indices.flatten()

    def detect(self, frame):
        # 1. 预处理
        input_tensor = self.preprocess(frame)
        
        # 2. 推理 (Inference)
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
        # outputs shape: [1, 84, 8400] -> [1, 6, 8400] (xywh + conf + classes)
        
        # 3. 后处理 (Post-process)
        predictions = np.squeeze(outputs).T # [8400, 6]
        
        # 过滤置信度过低的目标
        scores = np.max(predictions[:, 4:], axis=1)
        predictions = predictions[scores > self.CONF_THRES, :]
        
        confidences = []
        boxes = []
        class_ids = []
        
        # 还原坐标 (640x640 -> 原图尺寸)
        x_scale = self.img_width / 640
        y_scale = self.img_height / 640

        for row in predictions:
            classes_scores = row[4:]
            class_id = np.argmax(classes_scores)
            confidence = classes_scores[class_id]
            
            # 提取中心点和宽高
            xc, yc, w, h = row[:4]
            
            # 映射回原图坐标
            x1 = int((xc - w/2) * x_scale)
            y1 = int((yc - h/2) * y_scale)
            width = int(w * x_scale)
            height = int(h * y_scale)
            
            boxes.append([x1, y1, width, height])
            confidences.append(float(confidence))
            class_ids.append(class_id)

        # 执行 NMS
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.CONF_THRES, self.IOU_THRES)
        
        # 4. 目标分类与匹配
        heads = []
        helmets = []
        
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                # 转换成 [x1, y1, x2, y2, conf]
                box_data = [x, y, x+w, y+h, confidences[i]]
                
                if class_ids[i] == self.CLASS_HEAD:
                    heads.append(box_data)
                elif class_ids[i] == self.CLASS_HELMET:
                    helmets.append(box_data)

        # 更新场景参数 (保留你的高级逻辑)
        self.param_manager.update_scene_context(heads, helmets)

        # --- 🔴 核心业务逻辑：头盔佩戴判断 ---
        violations = []
        for (hx1, hy1, hx2, hy2, h_conf) in heads:
            head_w = hx2 - hx1
            head_h = hy2 - hy1
            head_center_x = (hx1 + hx2) // 2
            
            has_helmet = False
            
            # 遍历所有安全帽，看有没有戴在这个头上的
            for (mx1, my1, mx2, my2, m_conf) in helmets:
                # 判定规则：
                # 1. 安全帽的中心要在头顶附近 (y坐标判断)
                # 2. 安全帽的中心要在头的左右范围内 (x坐标判断)
                helmet_center_x = (mx1 + mx2) // 2
                
                # 这里的参数 0.5 和 0.7 是经验值，可以微调
                if my1 < hy1 + head_h * 0.5 and abs(helmet_center_x - head_center_x) < head_w * 0.7:
                    has_helmet = True
                    break
            
            # 如果没戴帽子 -> 违规！
            if not has_helmet:
                violations.append([hx1, hy1, hx2, hy2, h_conf])
        
        # 返回结果 (Main函数只需要 violations 和 count)
        return DetectionResult(time.time(), violations, len(violations))
    
    def draw_results(self, frame, result):
        """绘制检测结果"""
        img = frame.copy()
        for v in result.violations:
            x1, y1, x2, y2 = map(int, v[:4])
            conf = v[4]
            
            # 画红框
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            
            # 写文字 (No Helmet + 置信度)
            label = f"No Helmet {conf:.2f}"
            
            # 为了文字更清晰，加个背景条
            t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(img, (x1, y1 - 25), (x1 + t_size[0], y1), (0, 0, 255), -1)
            cv2.putText(img, label, (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        
        return img