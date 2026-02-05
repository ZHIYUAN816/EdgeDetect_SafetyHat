# edge_detector/src/main.py
"""
云边安全帽检测系统 [最终定稿版]
1. 驱动：DSHOW + 640x480 (Windows防崩/防糊)。
2. 网络：Ping 进程隔离 (防卡死)。
3. 逻辑：双重检查 (传完图再看网，防报错)。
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
from src.utils import save_detection_image, calculate_fps, validate_config, create_directories

try:
    from src.obs_client import HuaweiOBSClient
except ImportError:
    HuaweiOBSClient = None

class EdgeDetectorSystem:
    def __init__(self, config_file: str = "config/config.json"):
        self.config_file = config_file
        with open(config_file, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
            
        create_directories()
        
        self.state_manager = StateManager(config_file)
        self.storage = LocalStorage(self.config['database']['path'])
        self.detector = Detector(model_path=self.config['model_path'])
        
        huawei_cfg = self.config.get('huawei_cloud', {})
        self.huawei_client = HuaweiCloudClient(
            server_uri=huawei_cfg.get('server_uri'),
            port=huawei_cfg.get('port', 8883),
            device_id=huawei_cfg.get('device_id'),
            device_secret=huawei_cfg.get('device_secret')
        )

        self.obs_client = None
        if HuaweiOBSClient and 'obs' in self.config:
            try:
                self.obs_client = HuaweiOBSClient(self.config['obs'])
            except Exception:
                pass

        self.cap = None
        self.running = False
        self._last_violation_save_time = 0
        
        self.sync_thread = threading.Thread(target=self.background_sync_task, daemon=True)

    def start(self):
        """启动系统"""
        logging.info("🚀 系统正在启动...")
        try:
            self.perform_cleanup(days_to_keep=30)
            # 1. 摄像头初始化
            camera_idx = int(self.config.get('camera_index', 0))
            logging.info(f"📷 正在初始化摄像头 [{camera_idx}]...")
            
            # Windows 必选组合：DSHOW + 640x480
            self.cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            if not self.cap.isOpened():
                raise RuntimeError(f"❌ 无法打开摄像头 (索引: {camera_idx})")
            
            # 2. 后台异步连网
            self.state_manager.set_work_mode('offline')
            # threading.Thread(target=self._async_connect_task, daemon=True).start()
                
            # 3. 启动主循环
            self.running = True
            if not self.sync_thread.is_alive():
                self.sync_thread.start()
            
            logging.info("✅ 系统就绪，开始检测...")
            self.run()
        except Exception as e:
            logging.critical(f"💥 启动失败: {e}")
            self.stop()
            sys.exit(1)

# 定时清理
    def perform_cleanup(self, days_to_keep=30):
        # """
        # 🧹 [保洁阿姨] 清理超过指定天数的旧图片
        # """
        logging.info(f"🧹 正在清理 {days_to_keep} 天前的历史数据...")
        
        cleanup_dir = self.config['storage']['image_dir']
        now = time.time()
        # 截止时间 = 当前时间 - (天数 * 24小时 * 60分 * 60秒)
        cutoff_time = now - (days_to_keep * 86400)
        
        deleted_count = 0
        deleted_size_mb = 0.0

        try:
            # 遍历图片目录（包括 alarms 子目录）
            for root, dirs, files in os.walk(cleanup_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    try:
                        # 获取文件最后修改时间
                        file_mtime = os.path.getmtime(file_path)
                        
                        # 如果文件时间 早于 截止时间 -> 删！
                        if file_mtime < cutoff_time:
                            file_size = os.path.getsize(file_path)
                            os.remove(file_path)
                            
                            deleted_count += 1
                            deleted_size_mb += file_size / (1024 * 1024)
                    except Exception as e:
                        logging.warning(f"⚠️ 无法删除文件 {file}: {e}")
            
            if deleted_count > 0:
                logging.info(f"✨ 清理完成: 删除了 {deleted_count} 张过期图片, 释放空间 {deleted_size_mb:.2f} MB")
            else:
                logging.info("✨ 磁盘很干净，没有过期数据。")
                
        except Exception as e:
            logging.error(f"❌ 清理任务失败: {e}")

    def check_network_ping(self):
        """
        🔥 [探路兵] Ping www.baidu.com
        """
        try:
            # -n 1 (发1个包), -w 1000 (超时1秒)
            target = "www.baidu.com" 
            
            cmd = ['ping', '-n', '1', '-w', '1000', target]
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            
            result = subprocess.run(
                cmd, 
                stdout=subprocess.DEVNULL, 
                stderr=subprocess.DEVNULL, 
                startupinfo=startupinfo
            )
            return result.returncode == 0
        except Exception:
            return False

    def run(self):
        """主循环"""
        frame_count = 0
        start_time = time.time()
        fail_count = 0 
        
        try:
            while self.running and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    fail_count += 1
                    if fail_count > 50: break
                    time.sleep(0.01); continue
                fail_count = 0
                
                frame_count += 1
                detection_result = self.detector.detect(frame)
                annotated_frame = self.detector.draw_results(frame, detection_result)
                
                self.handle_detection_result(detection_result, annotated_frame)
                
                if frame_count % 30 == 0:
                    fps = calculate_fps(start_time, frame_count)
                    self.state_manager.update_metrics(fps=fps)
                    frame_count = 0; start_time = time.time()
                
                final_frame = self._draw_system_info(annotated_frame)
                cv2.imshow('Edge Detector', final_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.stop(); break
        except Exception as e:
            logging.error(f"❌ 主循环异常: {e}"); self.stop()

    def handle_detection_result(self, detection_result, annotated_frame):
        # 1. 基础检查：没违规直接走
        if detection_result.alarm_count == 0: return

        # 🔥🔥🔥 [新增] 核心门槛：置信度过滤 🔥🔥🔥
        # 只有当至少有一个违规目标的置信度 > 0.5 时，才算有效报警
        # 否则视为误报 (比如把篮球看成人头)，直接丢弃
        CONF_THRESHOLD = 0.50 
        
        is_valid_alarm = False
        if detection_result.violations:
            for v in detection_result.violations:
                # v[4] 是置信度 (confidence)
                try:
                    conf = float(v[4])
                    if conf >= CONF_THRESHOLD:
                        is_valid_alarm = True
                        break # 只要有一个实锤，这帧图就得存
                except:
                    is_valid_alarm = True # 防御性编程：万一格式不对，默认放行
        
        if not is_valid_alarm:
            # 所有的违规置信度都太低，认为是误报，直接忽略
            return

        self.state_manager.increment_alarms()
        # 2. 冷却时间 (防止刷屏)
        if (time.time() - self._last_violation_save_time) < 5.0: return
        self._last_violation_save_time = time.time()
        
        # 3. 存图
        filename = save_detection_image(annotated_frame, detection_result, self.config['storage']['image_dir'])
        
        # 4. 存库
        if filename:
            self.storage.save_alarm(detection_result, filename, "pending")
            logging.info(f"💾 [本地记录] 违规已抓拍 (有效置信度) -> {filename}")

    def process_single_alarm(self, alarm_record):
        # 第一关：初始检查
        if not self.huawei_client.is_connected: return False
        
        image_filename = alarm_record['image_filename']
        timestamp = alarm_record['timestamp']
        alarm_id = alarm_record['id']
        confidence = alarm_record.get('confidence', 0.0)

        # ------------------------------------------------
        # 干重活 (上传 OBS)
        # ------------------------------------------------
        final_url = image_filename
        if self.obs_client:
            local_path = os.path.join(self.config['storage']['image_dir'], "alarms", image_filename)
            obs_key = f"{datetime.fromtimestamp(timestamp).strftime('%Y%m%d')}/{image_filename}"
            if os.path.exists(local_path):
                # 这一步比较耗时
                url = self.obs_client.upload_image(local_path, obs_key)
                if url: final_url = url

        # ------------------------------------------------
        # 🔥🔥🔥 第二关：双重检查 (Double Check) 🔥🔥🔥
        # 防止 OBS 上传期间网络断了，导致 MQTT 报错
        # ------------------------------------------------
        if not self.huawei_client.is_connected:
            # logging.warning("🛑 传完图发现断网，放弃发送")
            return False

        # 发送 MQTT
        success = self.huawei_client.send_alarm_data(timestamp, final_url, "NO_HELMET", confidence)
        if success:
            self.storage.mark_as_sent(alarm_id)
            logging.info(f"✅ [同步成功] ID:{alarm_id}")
            return True
        return False

    def background_sync_task(self):
        """
        [最终稳定版] 后台同步任务
        新增：连接冷却 (Cooldown) 机制，防止网络抖动导致的“鬼畜重连”。
        """
        logging.info("🔄 [后台] 同步服务已启动 (等待网络状态变化...)")
        
        last_network_status = False 
        
        # 🔥🔥🔥 新增：记录上次尝试连接的时间 🔥🔥🔥
        last_connect_attempt_time = 0
        CONNECT_COOLDOWN = 5.0  # 冷却时间 5秒
        
        while self.running:
            try:
                # 1. 物理网络探测
                current_network_status = self.check_network_ping()

                # --- 状态变化播报 ---
                if current_network_status != last_network_status:
                    if current_network_status:
                        logging.info("🟢 [网络恢复] 物理线路已通，准备连接华为云...")
                    else:
                        logging.warning("🔴 [网络中断] 物理线路断开 (Ping 失败)，切换至离线模式")
                        self.state_manager.set_work_mode('offline')
                    last_network_status = current_network_status

                # 2. 根据状态干活
                if current_network_status:
                    # A. 有网状态
                    if not self.huawei_client.is_connected:
                        
                        # 🔥🔥🔥 核心修改：加个判断，别太急！ 🔥🔥🔥
                        now = time.time()
                        if now - last_connect_attempt_time > CONNECT_COOLDOWN:
                            last_connect_attempt_time = now # 更新尝试时间
                            
                            # 尝试连接
                            if self.huawei_client.connect():
                                logging.info("✅ [云端连接] 华为云 MQTT 连接成功！切换 ONLINE 模式")
                                self.state_manager.set_work_mode('online')
                                
                                # 连上后，尝试补发积压数据
                                alarms = self.storage.get_unsent_alarms(limit=5)
                                if alarms:
                                    logging.info(f"📦 [补发队列] 发现 {len(alarms)} 条历史数据，开始上传...")
                            else:
                                # 连不上？没事，冷却5秒后再试，别刷屏
                                pass
                        else:
                            # 冷却中... 休息一下
                            pass

                    else:
                        # 已经连上了，正常发数据
                        if self.state_manager.get_work_mode() != 'online':
                            self.state_manager.set_work_mode('online')
                        
                        alarms = self.storage.get_unsent_alarms(limit=3)
                        for alarm in alarms:
                            if not self.running: break
                            if not self.process_single_alarm(alarm):
                                break 
                            time.sleep(0.5) 
                else:
                    # B. 断网状态
                    if self.state_manager.get_work_mode() != 'offline':
                        self.state_manager.set_work_mode('offline')
                    time.sleep(2.0)

                time.sleep(1.0)

            except Exception as e:
                logging.error(f"❌ 后台异常: {e}")
                time.sleep(5)

    def _draw_system_info(self, frame):
        mode = self.state_manager.get_work_mode().upper()
        color = (0, 255, 0) if mode == 'ONLINE' else (0, 0, 255)
        text = f"Mode: {mode} | Alarms: {self.state_manager.state['alarms_today']}"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame

    def stop(self):
        self.running = False
        if self.sync_thread.is_alive():
            self.sync_thread.join(timeout=1.0)
        if self.cap: self.cap.release()
        if self.obs_client: self.obs_client.close()
        cv2.destroyAllWindows()
        os._exit(0)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
    try: app = EdgeDetectorSystem(); app.start()
    except Exception: pass