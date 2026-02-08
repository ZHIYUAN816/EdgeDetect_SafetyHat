import cv2
import onnxruntime as ort
import numpy as np
import time
from typing import List

# --- 1. 定义数据结构 (保持与 Main 对接的接口不变) ---
class DetectionResult:
    def __init__(self, timestamp: float, violations: List, alarm_count: int):
        self.timestamp = timestamp
        self.violations = violations  # 格式: [x1, y1, x2, y2, confidence]
        self.alarm_count = alarm_count

# 绘制头和帽子的测试
# class DetectionResult:
#     def __init__(self, timestamp: float, violations: List, heads: List, helmets: List, alarm_count: int):
#         self.timestamp = timestamp
#         self.violations = violations
#         # 新增这两个，方便画图调试
#         self.heads = heads
#         self.helmets = helmets
#         self.alarm_count = alarm_count

# --- 2. 检测器核心类 ---
class Detector:
    def __init__(self, model_path: str):
        # 初始化 ONNX Runtime (CPU模式)
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        # 类别定义 (0: Head, 1: Helmet)
        self.CLASS_HEAD = 0   
        self.CLASS_HELMET = 1
        
        # --- 🔴 核心策略：双阈值 + 包含逻辑 ---
        self.CONF_THRES = 0.25      # [海选] 侦测门槛：低！为了不漏掉任何一个模糊的帽子/头
        self.VIOLATION_THRES = 0.55 # [决赛] 报警门槛：高！只有AI非常确信是人头时，才敢报违规
        self.IOU_THRES = 0.45       # NMS去重阈值

# 处理视频流喂给onnx模型
    def preprocess(self, frame):
        """图像预处理: Resize -> Transpose -> Normalize"""
        self.img_height, self.img_width = frame.shape[:2]
        img = cv2.resize(frame, (640, 640))
        img = img.transpose((2, 0, 1)) # HWC -> CHW
        img = np.expand_dims(img, 0).astype(np.float32) / 255.0
        return img

    def detect(self, frame):
        # 1. 预处理
        input_tensor = self.preprocess(frame)
        
        # 2. 推理
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
        
        # 3. 输出解析 (适配 YOLOv8/v11 输出格式 [1, 84, 8400])
        predictions = np.squeeze(outputs)
        if predictions.shape[0] < predictions.shape[1]: 
            predictions = predictions.T 

        # 4. 初步筛选 (用低门槛 CONF_THRES)
        scores = np.max(predictions[:, 4:], axis=1)
        # true false
        valid_idxs = scores > self.CONF_THRES   
        predictions = predictions[valid_idxs]
        scores = scores[valid_idxs]

        # 5. 坐标还原与分类
        temp_heads, head_scores = [], []
        temp_helmets, helmet_scores = [], []
        x_scale, y_scale = self.img_width / 640, self.img_height / 640

        for i, row in enumerate(predictions):
            cls_id = np.argmax(row[4:])
            conf = scores[i]
            xc, yc, w, h = row[:4]
            
            # 还原回原图坐标 (左上角 x1, y1)
            x1 = int((xc - w/2) * x_scale)
            y1 = int((yc - h/2) * y_scale)
            width, height = int(w * x_scale), int(h * y_scale)
            
            # 边界保护 (防止画框超出图片)
            x1, y1 = max(0, x1), max(0, y1)
            
            if cls_id == self.CLASS_HEAD:
                temp_heads.append([x1, y1, width, height])
                head_scores.append(float(conf))
            elif cls_id == self.CLASS_HELMET:
                temp_helmets.append([x1, y1, width, height])
                helmet_scores.append(float(conf))

        # 6. 解耦 NMS (头和帽分别去重，防止互杀)
        head_indices = cv2.dnn.NMSBoxes(temp_heads, head_scores, self.CONF_THRES, self.IOU_THRES)
        helmet_indices = cv2.dnn.NMSBoxes(temp_helmets, helmet_scores, self.CONF_THRES, self.IOU_THRES)

        # 重构列表: [x1, y1, x2, y2, conf]
        heads = [[temp_heads[i][0], temp_heads[i][1], temp_heads[i][0]+temp_heads[i][2], temp_heads[i][1]+temp_heads[i][3], head_scores[i]] for i in (head_indices.flatten() if len(head_indices)>0 else [])]
        helmets = [[temp_helmets[i][0], temp_helmets[i][1], temp_helmets[i][0]+temp_helmets[i][2], temp_helmets[i][1]+temp_helmets[i][3], helmet_scores[i]] for i in (helmet_indices.flatten() if len(helmet_indices)>0 else [])]

        # --- 🔴 7. 核心业务逻辑 (包含关系判定) ---
        violations = []
        
        for h in heads:
            hx1, hy1, hx2, hy2, h_conf = h
            head_area = (hx2 - hx1) * (hy2 - hy1)
            
            is_protected = False # 默认这个头是“裸奔”的

            # 遍历所有 Helmet 框，检查是否包裹了这个 Head
            for m in helmets:
                mx1, my1, mx2, my2, m_conf = m
                
                # 计算交集 (Intersection)
                xx1 = max(hx1, mx1)
                yy1 = max(hy1, my1)
                xx2 = min(hx2, mx2)
                yy2 = min(hy2, my2)
                
                w_inter = max(0, xx2 - xx1)
                h_inter = max(0, yy2 - yy1)
                inter_area = w_inter * h_inter
                
                # 判定标准：交集面积占 Head 面积 50% 以上 -> 视为被帽子保护
                if inter_area / (head_area + 1e-6) > 0.5:
                    is_protected = True
                    break
            
            # 如果头没有被保护 (is_protected = False) -> 判定违规
            if not is_protected:
                # 🛡️ 双阈值策略：报警时必须确认它是真的人头 (置信度 > 0.55)
                # 防止把模糊的背景误报为违规
                if h_conf > self.VIOLATION_THRES:
                    violations.append(h)

        # return DetectionResult(time.time(), violations, len(violations))
        # 把 heads 和 helmets 也传出去，方便画图
        return DetectionResult(time.time(), violations, heads, helmets, len(violations))

    def draw_results(self, frame, result):
        """绘制检测结果 (只画违规红框)"""
        img = frame.copy()
        for v in result.violations:
            x1, y1, x2, y2 = map(int, v[:4])
            conf = v[4]
            
            # 画红框
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            
            # 画文字标签背景
            label = f"NO HELMET {conf:.2f}"
            t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(img, (x1, y1 - 25), (x1 + t_size[0], y1), (0, 0, 255), -1)
            
            # 画白色文字
            cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
        return img


    # 绘制head和helmet测试用
    # def draw_results(self, frame, result):
    #     img = frame.copy()

    #     # 1. 先画所有的安全帽 (绿色 - 代表安全资源)
    #     for h in result.helmets:
    #         x1, y1, x2, y2 = map(int, h[:4])
    #         # 绿色框，线稍微细一点 (1)
    #         cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
    #         # 写上 Helmet 字样
    #         cv2.putText(img, "Helmet", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    #     # 2. 画所有的头 (蓝色 - 代表检测到的目标)
    #     for h in result.heads:
    #         x1, y1, x2, y2 = map(int, h[:4])
    #         # 蓝色框
    #         cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 1)

    #     # 3. 最后画违规红框 (红色 - 覆盖在上面，最显眼)
    #     for v in result.violations:
    #         x1, y1, x2, y2 = map(int, v[:4])
    #         conf = v[4]
            
    #         # 粗红框 (2)
    #         cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            
    #         # 标签背景
    #         label = f"NO HELMET {conf:.2f}"
    #         t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    #         cv2.rectangle(img, (x1, y1 - 25), (x1 + t_size[0], y1), (0, 0, 255), -1)
    #         cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
    #     return img