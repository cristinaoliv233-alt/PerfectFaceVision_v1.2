import csv
from datetime import datetime
from pathlib import Path

class EventLogger:
    def __init__(self, path="logs/events.csv"):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self._ensure_header()

    def _ensure_header(self):
        if not self.path.exists():
            with self.path.open("w",newline="",encoding="utf-8") as f:
                csv.writer(f).writerow(["timestamp","event","face_id","details"])

    def log(self,event,face_id="",details=""):
        with self.path.open("a",newline="",encoding="utf-8") as f:
            csv.writer(f).writerow([
                datetime.now().astimezone().isoformat(timespec="seconds"),
                event,face_id,details
            ])
