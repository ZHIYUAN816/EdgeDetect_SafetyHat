# src/mqtt_client.py
import sys
import os
import json
import logging
import datetime 
import time
import socket 

# --- 路径修正 ---
current_dir = os.path.dirname(os.path.abspath(__file__)) 
project_root = os.path.dirname(current_dir) 
sdk_path = os.path.join(project_root, 'libs', 'iot-device-sdk-python')
sys.path.append(sdk_path)

# --- 导入 SDK ---
try:
    from iot_device_sdk_python.iot_device import IotDevice
    from iot_device_sdk_python.client.client_conf import ClientConf
    from iot_device_sdk_python.client.connect_auth_info import ConnectAuthInfo
    from iot_device_sdk_python.client.request.service_property import ServiceProperty
    from iot_device_sdk_python.client.listener.default_publish_action_listener import DefaultPublishActionListener
except ImportError:
    logging.error("❌ 无法导入华为云 SDK")
    IotDevice = None

CA_CERT_PATH = os.path.join(project_root, 'resources', 'root.pem')

class HuaweiCloudClient:
    def __init__(self, server_uri: str, port: int, device_id: str, device_secret: str, product_id: str = None):
        self.server_uri = server_uri
        self.port = int(port)
        self.device_id = device_id
        self.device_secret = device_secret
        self.device = None
        self._is_connected = False 

    @property
    def is_connected(self):
        return self._is_connected

    def _check_physical_network(self):
        """
        [辅助熔断] 发送数据前的最后一道防线
        """
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(0.5) 
            result = sock.connect_ex((self.server_uri, self.port))
            sock.close()
            return result == 0
        except Exception:
            return False

    def connect(self):
        """连接到华为云"""
        if IotDevice is None: return False
        try:
            # logging.info(f"⏳ 连接中: {self.server_uri} ...")
            
            # 🔥🔥🔥 [关键修复] 防止“僵尸连接”互踢 🔥🔥🔥
            # 如果之前有旧的设备对象，先把它杀了！
            if self.device is not None:
                try:
                    self.device.disconnect()
                except:
                    pass
                self.device = None
            # 🔥🔥🔥🔥🔥🔥🔥🔥🔥🔥🔥🔥🔥🔥🔥🔥🔥🔥🔥🔥

            # 1. 物理层检查 (可选，因为 main.py 已经做过 Ping 了，这里双重保险)
            if not self._check_physical_network():
                # logging.warning("⚠️ 物理端口不通")
                self._is_connected = False
                return False

            # 2. 配置认证
            connect_auth_info = ConnectAuthInfo()
            connect_auth_info.server_uri = self.server_uri
            connect_auth_info.port = self.port
            connect_auth_info.id = self.device_id
            connect_auth_info.secret = self.device_secret
            
            if os.path.exists(CA_CERT_PATH):
                connect_auth_info.iot_cert_path = CA_CERT_PATH

            client_conf = ClientConf(connect_auth_info)
            client_conf.command_timeout = 2000 

            # 3. 创建新对象并连接
            self.device = IotDevice(client_conf)

            if self.device.connect() == 0:
                logging.info("✅ 华为云连接成功")
                self._is_connected = True
                return True
            else:
                self._is_connected = False
                return False
        except Exception as e:
            logging.warning(f"⚠️ 连接异常: {e}")
            self._is_connected = False
            return False

    def send_alarm_data(self, timestamp: float, image_path: str, violation_type: str, confidence: float):
        """发送告警数据"""
        
        if not self._is_connected or not self.device:
            return False

        # 再次确认物理网络，防止卡死 SDK
        if not self._check_physical_network():
            self._is_connected = False 
            return False

        try:
            timestamp_str = datetime.datetime.fromtimestamp(timestamp).isoformat()
            
            service_property = ServiceProperty()
            service_property.service_id = 'alarm_data'
            service_property.properties = {
                "timestamp": timestamp_str,
                "image_path": image_path,
                "violation_type": violation_type,
                "confidence": round(confidence, 2)
            }
            services_list = [service_property]

            listener = DefaultPublishActionListener()
            self.device.get_client().report_properties(services_list, listener)
            
            return True

        except Exception as e:
            logging.warning(f"⚠️ 发送异常: {e}")
            self._is_connected = False 
            return False

    def disconnect(self):
        try:
            if self.device: self.device.disconnect()
        except: pass
        self._is_connected = False