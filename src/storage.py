# src/storage.py
import sqlite3
import os
import logging
from typing import List, Dict

class LocalStorage:
    def __init__(self, db_path: str = "data/db/edge_data.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_tables()

    def _init_tables(self):
        """只初始化 alarms 表"""
        try:
            self.db.execute('''CREATE TABLE IF NOT EXISTS alarms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                alarm_count INTEGER NOT NULL,
                confidence REAL DEFAULT 0.0,
                image_filename TEXT,
                sent_to_cloud BOOLEAN DEFAULT 0,
                created_at REAL DEFAULT (strftime('%s', 'now'))
            )''')
            self.db.commit()
        except Exception as e:
            logging.error(f"❌ 数据库错误: {e}")

    def save_alarm(self, detection_result, filename: str, status: str = "pending"):
        try:
            max_conf = 0.0
            if detection_result.violations:
                for v in detection_result.violations:
                    try: 
                        c = float(v[4])
                        if c > max_conf: max_conf = c
                    except: pass

            self.db.execute(
                "INSERT INTO alarms (timestamp, alarm_count, confidence, image_filename, sent_to_cloud) VALUES (?, ?, ?, ?, ?)",
                (detection_result.timestamp, detection_result.alarm_count, max_conf, filename, 0)
            )
            self.db.commit()
        except Exception as e:
            logging.error(f"❌ 写库失败: {e}")

    def get_unsent_alarms(self, limit: int = 5) -> List[Dict]:
        try:
            cursor = self.db.execute(
                "SELECT id, timestamp, image_filename, confidence FROM alarms WHERE sent_to_cloud = 0 ORDER BY timestamp ASC LIMIT ?",
                (limit,)
            )
            rows = cursor.fetchall()
            return [{'id': r[0], 'timestamp': r[1], 'image_filename': r[2], 'confidence': r[3]} for r in rows]
        except Exception:
            return []

    def mark_as_sent(self, alarm_id: int):
        try:
            self.db.execute("UPDATE alarms SET sent_to_cloud = 1 WHERE id = ?", (alarm_id,))
            self.db.commit()
        except Exception: pass

    def close(self):
        self.db.close()