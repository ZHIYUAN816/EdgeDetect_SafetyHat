# src/obs_client.py
import logging
import os
import traceback

# 尝试导入华为云 OBS SDK
try:
    from obs import ObsClient 
except ImportError:
    logging.error("❌ 缺少 obs 库，请运行: pip install esdk-obs-python")
    ObsClient = None

class HuaweiOBSClient:
    def __init__(self, config):
        """
        初始化 OBS 客户端
        config: 对应 config.json 里的 'obs' 部分
        """
        if ObsClient is None:
            raise ImportError("未安装 esdk-obs-python 库")

        self.endpoint = config.get('endpoint', 'https://obs.cn-south-1.myhuaweicloud.com')
        self.access_key = config.get('access_key')
        self.secret_key = config.get('secret_key')
        self.bucket_name = config.get('bucket_name')
        
        self.client = None
        try:
            self.client = ObsClient(
                access_key_id=self.access_key,
                secret_access_key=self.secret_key,
                server=self.endpoint
            )
            logging.info("✅ OBS 客户端初始化成功")
        except Exception as e:
            logging.error(f"❌ OBS 客户端初始化失败: {e}")

    def upload_image(self, local_file_path, object_key):
        """
        上传图片到 OBS
        :param local_file_path: 本地图片绝对路径
        :param object_key: 云端存储的文件名 (例如: 2026/02/05/alarm_123.jpg)
        :return: 成功返回图片的云端访问 URL，失败返回 None
        """
        if not self.client:
            return None

        try:
            # 上传文件
            resp = self.client.putFile(self.bucket_name, object_key, local_file_path)
            
            if resp.status < 300:
                # 拼接访问 URL
                # 去掉 endpoint 前面的 https:// (为了拼接干净)
                endpoint_clean = self.endpoint.replace('https://', '').replace('http://', '')
                url = f"https://{self.bucket_name}.{endpoint_clean}/{object_key}"
                logging.info(f"☁️ 图片上传 OBS 成功: {url}")
                return url
            else:
                logging.error(f"❌ OBS 上传失败，错误码: {resp.status}, 消息: {resp.errorMessage}")
                return None
        except Exception as e:
            logging.error(f"❌ OBS 上传异常: {e}")
            traceback.print_exc()
            return None
            
    def close(self):
        if self.client:
            self.client.close()