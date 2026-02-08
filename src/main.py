# edge_detector/src/main.py
"""
云边安全帽检测系统 [最终完美修复版]
1. 驱动：DSHOW + 640x480 (Windows防崩/防糊)。
2. 网络：Ping 进程隔离 (防卡死)。
3. 逻辑：全状态同步 + CPU/内存监控。
"""

import cv2
import time
import json
import os
import sys
import threading
import logging
import subprocess
from datetime import datetime

# --- 路径设置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)
libs_dir = os.path.join(project_root, "libs")
sys.path.insert(0, libs_dir)

# --- 模块导入 ---
from src.detector import Detector, DetectionResult
from src.storage import LocalStorage
from src.mqtt_client import HuaweiCloudClient
from src.state_manager import StateManager
# 🔥【修复】补上了 get_system_metrics
from src.utils import save_detection_image, calculate_fps, validate_config, create_directories, get_system_metrics

try:
    from src.obs_client import HuaweiOBSClient
except ImportError:
    HuaweiOBSClient = None

class EdgeDetectorSystem:
    def __init__(self, config_file: str = "config/config.json"):
        self.config_file = config_file
        with open(config_file, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        
        # 1. 创建目录
        create_directories()
        
        # 2. 初始化核心组件
        self.state_manager = StateManager(config_file)
        self.storage = LocalStorage(self.config['database']['path'])
        self.detector = Detector(model_path=self.config['model_path'])
        
        # 3. 配置华为云
        huawei_cfg = self.config.get('huawei_cloud', {})
        self.huawei_client = HuaweiCloudClient(
            server_uri=huawei_cfg.get('server_uri'),
            port=huawei_cfg.get('port', 8883),
            device_id=huawei_cfg.get('device_id'),
            device_secret=huawei_cfg.get('device_secret')
        )

        # 4. 配置 OBS
        self.obs_client = None
        if HuaweiOBSClient and 'obs' in self.config:
            try:
                self.obs_client = HuaweiOBSClient(self.config['obs'])
            except Exception:
                pass

        # 5. 系统状态变量
        self.cap = None
        self.running = False
        self._last_violation_save_time = 0
        self.alarm_interval = 5.0 
        
        # 6. 后台线程预备
        self.sync_thread = threading.Thread(target=self.background_sync_task, daemon=True)

    def check_network_ping(self, host="www.baidu.com"):
        """使用 Ping 检查物理网络 (进程隔离，防卡死)"""
        try:
            if sys.platform.startswith("win"):
                cmd = ["ping", "-n", "1", "-w", "1000", host]
                creationflags = subprocess.CREATE_NO_WINDOW
            else:
                cmd = ["ping", "-c", "1", "-W", "1", host]
                creationflags = 0
            
            subprocess.run(
                cmd, 
                stdout=subprocess.DEVNULL, 
                stderr=subprocess.DEVNULL, 
                check=True,
                creationflags=creationflags
            )
            return True
        except (subprocess.CalledProcessError, Exception):
            return False

    def process_single_alarm(self, alarm):
        """处理单条告警上传"""
        if not self.huawei_client.is_connected:
            return False

        image_filename = alarm['image_filename']
        local_path = os.path.join("data/images/alarms", image_filename)
        
        if not os.path.exists(local_path):
            logging.error(f"❌ 图片文件丢失: {local_path}")
            self.storage.mark_as_sent(alarm['id']) # 防止卡死
            return True

        # 1. 上传图片到 OBS
        image_url = None
        if self.obs_client:
            year_month = datetime.now().strftime("%Y/%m/%d")
            object_key = f"{year_month}/{image_filename}"
            image_url = self.obs_client.upload_image(local_path, object_key)
        
        # 2. 发送 MQTT 数据
        if not self.huawei_client.is_connected: 
            return False
            
        final_url = image_url if image_url else "http://no-obs-configured.com/error.jpg"
        
        success = self.huawei_client.send_alarm_data(
            timestamp=alarm['timestamp'],
            image_path=final_url,
            violation_type="helmet_missing",
            confidence=alarm['confidence']
        )
        
        # 3. 标记为已发送
        if success:
            self.storage.mark_as_sent(alarm['id'])
            logging.info(f"✅ [同步成功] ID: {alarm['id']}")
            return True
        else:
            return False

    def background_sync_task(self):
        """后台同步线程：负责连网和传数据"""
        last_network_status = False
        last_connect_time = 0
        
        while self.running:
            try:
                # 1. 检查物理网络
                current_network_status = self.check_network_ping()
                
                # 状态变化日志
                if current_network_status and not last_network_status:
                    logging.info("🟢 网络已恢复 - 准备重连")
                elif not current_network_status and last_network_status:
                    logging.warning("🔴 网络中断 - 切换至离线模式")
                    self.state_manager.set_work_mode('offline')
                    self.state_manager.set_cloud_connected(False) # 🔥 同步状态
                
                last_network_status = current_network_status

                # 2. 尝试连接华为云
                if current_network_status:
                    if not self.huawei_client.is_connected:
                        if time.time() - last_connect_time > 5.0: # 冷却5秒
                            if self.huawei_client.connect():
                                self.state_manager.set_work_mode('online')
                                self.state_manager.set_cloud_connected(True) # 🔥 同步状态
                            last_connect_time = time.time()
                    
                    # 3. 处理积压数据
                    if self.huawei_client.is_connected:
                        alarms = self.storage.get_unsent_alarms(limit=3)
                        for alarm in alarms:
                            if not self.running: break
                            if not self.process_single_alarm(alarm):
                                break 
                            time.sleep(0.5) 
                else:
                    # 断网休眠
                    time.sleep(2.0)

                time.sleep(1.0)

            except Exception as e:
                logging.error(f"❌ 后台异常: {e}")
                time.sleep(5)

    def _draw_system_info(self, frame, fps=0.0):
        mode = self.state_manager.get_work_mode().upper()
        
        # 获取最新的 CPU/内存 数据
        metrics = self.state_manager.state['system_metrics']
        cpu = metrics.get('cpu_usage', 0)
        
        color = (0, 255, 0) if mode == 'ONLINE' else (0, 0, 255)
        
        # 第一行：模式 + 报警数
        text1 = f"Mode: {mode} | Alarms: {self.state_manager.state['alarms_today']}"
        cv2.putText(frame, text1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # 第二行：FPS + CPU
        text2 = f"FPS: {fps:.1f} | CPU: {cpu}%"
        cv2.putText(frame, text2, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        return frame

    def perform_cleanup(self, days=30):
        """清理过期图片"""
        try:
            import time
            current_time = time.time()
            cutoff_time = current_time - (days * 86400)
            img_dir = "data/images/alarms"
            
            if not os.path.exists(img_dir): return
            
            count = 0
            for f in os.listdir(img_dir):
                fp = os.path.join(img_dir, f)
                if os.path.isfile(fp):
                    if os.path.getmtime(fp) < cutoff_time:
                        os.remove(fp)
                        count += 1
            if count > 0:
                logging.info(f"🧹 自动清理了 {count} 张过期图片")
        except Exception as e:
            logging.warning(f"⚠️ 清理失败: {e}")

    def run_detection_loop(self):
        """主检测循环 (UI + YOLO)"""
        logging.info("🚀 系统启动中...")
        
        # Windows 推荐使用 DSHOW 后端，索引 0
        self.cap = cv2.VideoCapture(self.config['camera_index'], cv2.CAP_DSHOW)
        
        # 设置分辨率 (降低分辨率提速)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cap.isOpened():
            logging.error("❌ 无法打开摄像头！请检查连接。")
            return

        self.running = True
        self.sync_thread.start() # 启动外卖员
        
        # FPS 计算相关
        frame_count = 0
        start_time = time.time()
        fps = 0.0

        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    logging.warning("⚠️ 摄像头丢帧")
                    time.sleep(0.1)
                    continue

                # 1. YOLO 推理
                result = self.detector.detect(frame)
                
                # 2. 报警逻辑
                now = time.time()
                if result.alarm_count > 0:
                    # 冷却检查 (防抖)
                    if now - self._last_violation_save_time > self.alarm_interval:
                        logging.info(f"🚨 发现违规！置信度: {[round(v[4],2) for v in result.violations]}")
                        
                        # 存图
                        filename = save_detection_image(frame, result.violations)
                        
                        if filename:
                            # 存库
                            self.storage.save_alarm(result, filename)
                            # 更新计数器
                            self.state_manager.increment_alarms()
                            # 记录时间
                            self._last_violation_save_time = now
                
                # 3. 绘制画面
                frame = self.detector.draw_results(frame, result)
                
                # 4. 计算 FPS 并更新系统状态
                frame_count += 1
                if frame_count % 30 == 0: # 每30帧算一次，省资源
                    fps = calculate_fps(start_time, frame_count)
                    
                    # 🔥【修复】更新 CPU/内存 指标
                    sys_metrics = get_system_metrics()
                    self.state_manager.update_metrics(
                        fps=fps,
                        cpu=sys_metrics['cpu_usage'],
                        mem=sys_metrics['memory_usage']
                    )
                    
                    start_time = time.time()
                    frame_count = 0

                # 5. 绘制信息板
                frame = self._draw_system_info(frame, fps)

                cv2.imshow("Edge Detector (Press 'q' to exit)", frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.stop()
                    break
        
        except KeyboardInterrupt:
            self.stop()
        finally:
            self.stop()

    def start(self):
        """系统入口"""
        # 启动时清理旧数据
        self.perform_cleanup(self.config['storage']['max_local_days'])
        self.run_detection_loop()

    def stop(self):
        """安全停止"""
        logging.info("🛑 正在停止系统...")
        self.running = False
        
        if self.sync_thread.is_alive():
            self.sync_thread.join(timeout=1.0)
            
        if self.cap:
            self.cap.release()
            
        cv2.destroyAllWindows()
        
        # 关机前最后保存一次状态
        self.state_manager.save_persistent_state()
        logging.info("👋 系统已关闭")

if __name__ == "__main__":
    # 配置日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%H:%M:%S'
    )
    
    system = EdgeDetectorSystem()
    system.start()