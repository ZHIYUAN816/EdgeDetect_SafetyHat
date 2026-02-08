# 云边缘安全帽检测系统

Sentinel Edge 智慧工厂实时安全违规检测系统，支持本地存储和云端同步。

## 架构特点

- **边缘计算**: 本地AI检测，减少云端负载
- **容错设计**: 网络断开时本地缓存，恢复后同步
- **工业标准**: MQTT通信，SQLite本地存储
- **状态管理**: 双向连接监控，工作模式自动切换

## 项目结构
edge_detector/  
├── main.py # 主程序入口  
├── config/  
│ └── config.json # 配置文件  
├── libs/ # 华为Iotda Python SDK  
├── models/  
│ └── best.onnx # AI模型文件  
├── data/ # 数据存储目录  
│ ├── db/ # 数据库目录  
│ │ └── edge_data.db # SQLite数据库文件  
│ └── images/ # 图片存储目录  
│ │ └── alarms/ # 告警截图  
├── src/ # 源代码目录  
│ ├── detector.py # AI检测引擎  
│ ├── storage.py # 本地存储管理  
│ ├── mqtt_client.py # MQTT通信  
│ ├── obs_client.py # Obs Http通信  
│ ├── state_manager.py # 状态管理  
│ └── utils.py # 工具函数  
│ └── main.py # 主函数  
└── requirements.txt # 依赖包列表  
