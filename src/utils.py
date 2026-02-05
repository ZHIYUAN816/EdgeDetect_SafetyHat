# src/utils.py
import os
import cv2
import time
import logging

try:
    import psutil
except ImportError:
    psutil = None

def create_directories(config=None):
    """
    [紧急修复版] 
    兼容 main.py 的调用方式 (不传参数也能跑)。
    直接创建默认的核心目录，防止报错。
    """
    # 无论配置是啥，这几个核心目录必须有
    # 使用相对路径，确保在 data 目录下
    dirs = [
        "data/images",
        "data/images/alarms",
        "data/db",
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def save_detection_image(frame, detections, save_dir: str = "data/images") -> str:
    """保存报警图片"""
    try:
        # 强制存到 alarms 子目录
        target_dir = os.path.join(save_dir, "alarms")
        os.makedirs(target_dir, exist_ok=True)
        
        timestamp = int(time.time())
        filename = f"alarm_{timestamp}.jpg"
        filepath = os.path.join(target_dir, filename)
        
        # 压缩存图 (质量85足够清晰且省空间)
        cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return filename
    except Exception as e:
        logging.error(f"❌ 存图失败: {e}")
        return None

def get_system_metrics() -> dict:
    """获取系统负载"""
    if not psutil: return {'cpu_usage': 0, 'memory_usage': 0, 'disk_usage': 0}
    try:
        return {
            'cpu_usage': psutil.cpu_percent(),
            'memory_usage': psutil.virtual_memory().percent,
            'disk_usage': psutil.disk_usage('/').percent
        }
    except:
        return {'cpu_usage': 0, 'memory_usage': 0, 'disk_usage': 0}

def calculate_fps(start_time: float, frame_count: int) -> float:
    duration = time.time() - start_time
    return frame_count / duration if duration > 0 else 0.0

def validate_config(config: dict) -> bool:
    """最简配置检查"""
    return 'huawei_cloud' in config and 'model_path' in config