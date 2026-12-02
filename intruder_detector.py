import json
import os
import uuid
from datetime import datetime
from threading import RLock


class IntruderDetector:
    VERSION = "2.0.0"
    MAX_LOGS = 5000

    def __init__(self, logger=None):
        self.file_path = os.path.join(os.path.dirname(__file__), "intruder_logs.json")
        self.logger = logger
        self._lock = RLock()
        self.logs = []
        self.last_event = None
        self.load_logs()
        print("Intruder Detector Loaded")

    def load_logs(self):
        with self._lock:
            if not os.path.exists(self.file_path):
                self.save_logs()
                return
            try:
                with open(self.file_path, "r", encoding="utf-8") as file:
                    data = json.load(file)
                self.logs = data.get("logs", []) if isinstance(data, dict) else []
                if not isinstance(self.logs, list):
                    self.logs = []
            except (OSError, json.JSONDecodeError, TypeError):
                self.logs = []
                self.save_logs()
            self.logs = [x for x in self.logs if isinstance(x, dict)][-self.MAX_LOGS:]
            self.last_event = self.logs[-1] if self.logs else None

    def save_logs(self):
        with self._lock:
            os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
            temp_path = self.file_path + ".tmp"
            with open(temp_path, "w", encoding="utf-8") as file:
                json.dump({"logs": self.logs[-self.MAX_LOGS:]}, file, indent=4, ensure_ascii=False)
            os.replace(temp_path, self.file_path)

    def detect_unknown(self, image_path, location="system", source="face_auth", confidence=None):
        log = {"event_id": str(uuid.uuid4()), "type": "unknown_face", "image": str(image_path) if image_path is not None else None, "location": str(location or "system"), "source": str(source or "face_auth"), "confidence": confidence, "time": datetime.now().isoformat(), "alert_sent": False}
        with self._lock:
            self.logs.append(log)
            self.logs = self.logs[-self.MAX_LOGS:]
            self.last_event = log
            self.save_logs()
        if self.logger is not None and hasattr(self.logger, "intruder_detected"):
            try:
                self.logger.intruder_detected(log["image"] or "unknown")
            except Exception:
                pass
        return {"status": "intruder_detected", "event": log}

    def mark_alert_sent(self, event_id):
        with self._lock:
            for log in reversed(self.logs):
                if log.get("event_id") == event_id:
                    log["alert_sent"] = True
                    log["alert_sent_at"] = datetime.now().isoformat()
                    self.save_logs()
                    return True
        return False

    def get_logs(self, limit=None, unread_only=False):
        with self._lock:
            logs = [x for x in self.logs if not unread_only or not x.get("alert_sent", False)]
            if limit is not None:
                try:
                    limit = max(0, int(limit))
                    logs = logs[-limit:] if limit else []
                except (TypeError, ValueError):
                    pass
            return list(logs)

    def get_event(self, event_id):
        with self._lock:
            for log in reversed(self.logs):
                if log.get("event_id") == event_id:
                    return dict(log)
        return None

    def clear_logs(self):
        with self._lock:
            count = len(self.logs)
            self.logs = []
            self.last_event = None
            self.save_logs()
            return count

    def health(self):
        with self._lock:
            return {"status": "healthy", "version": self.VERSION, "logs": len(self.logs), "pending_alerts": sum(1 for x in self.logs if not x.get("alert_sent", False)), "storage": self.file_path, "last_event": self.last_event.get("event_id") if self.last_event else None}

    def get_diagnostics(self):
        return self.health()