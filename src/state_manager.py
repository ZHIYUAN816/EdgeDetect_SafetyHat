# src/state_manager.py
import time
import json
import os
import logging
from typing import Dict, Any

class StateManager:
    def __init__(self, config_file: str = "config/config.json"):
        self.config_file = config_file
        self.state_file = "data/db/state.json"
        
        # 默认状态模板
        self.state = {
            'device_id': 'edge_detector_001',
            'cloud_connected': False,
            'work_mode': 'offline',
            'last_heartbeat': 0,
            'last_status_update': 0,
            'local_cache_size': 0,
            'reconnect_count': 0,
            'system_metrics': {'cpu_usage': 0.0, 'memory_usage': 0.0, 'disk_usage': 0.0, 'detection_fps': 0.0},
            'alarms_today': 0,
            'startup_time': time.time()
        }
        
        # 尝试加载 Config 里的 device_id
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
                self.state['device_id'] = cfg.get('huawei_cloud', {}).get('device_id', 'edge_detector_001')
        except: pass

        # 1. 加载旧状态
        self._load_persistent_state()
        
        # 2. 【关键修复】初始化完成立刻保存一次
        # 确保 last_status_update 被更新，防止它一直是 0
        self.save_persistent_state()

    def _load_persistent_state(self):
        """加载持久化状态 (每日重置逻辑)"""
        try:
            if os.path.exists(self.state_file):
                with open(self.state_file, 'r') as f:
                    saved = json.load(f)
                
                # 检查是不是今天
                saved_time = saved.get('last_status_update', 0)
                is_same_day = time.strftime('%Y%m%d', time.localtime(saved_time)) == \
                              time.strftime('%Y%m%d', time.localtime(time.time()))
                
                if is_same_day:
                    self.state['alarms_today'] = saved.get('alarms_today', 0)
                else:
                    self.state['alarms_today'] = 0 # 新的一天，归零
                    
        except Exception as e:
            logging.warning(f"⚠️ 状态加载失败: {e}")

    def save_persistent_state(self):
        """保存状态到 JSON"""
        try:
            os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
            self.state['last_status_update'] = time.time()
            with open(self.state_file, 'w') as f:
                json.dump(self.state, f, indent=2)
        except: pass

    def set_cloud_connected(self, connected: bool):
        if not connected and self.state['cloud_connected']:
            self.state['reconnect_count'] += 1
        self.state['cloud_connected'] = connected
        self.save_persistent_state()

    def update_metrics(self, cpu=None, mem=None, disk=None, fps=None):
        if cpu: self.state['system_metrics']['cpu_usage'] = cpu
        if mem: self.state['system_metrics']['memory_usage'] = mem
        if disk: self.state['system_metrics']['disk_usage'] = disk
        if fps: self.state['system_metrics']['detection_fps'] = round(fps, 2)
        # 不频繁保存，只更新内存

    def increment_alarms(self):
        """增加今日告警数"""
        self.state['alarms_today'] += 1
        self.save_persistent_state()
    
    # 兼容旧名字，防止报错
    # def increment_alarms_today(self):
    #     self.increment_alarms()

    def get_work_mode(self) -> str:
        return self.state.get('work_mode', 'offline')
    
    def set_work_mode(self, mode: str):
        self.state['work_mode'] = mode
        self.save_persistent_state()
        
    # def is_online(self) -> bool:
    #     return self.state['work_mode'] == 'online'