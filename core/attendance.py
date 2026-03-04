import os
import threading
from datetime import datetime, timedelta

from dotenv import load_dotenv

from core import database

load_dotenv()

COOLDOWN_MINUTES = int(os.getenv("COOLDOWN_MINUTES", "20"))


class AttendanceManager:

    def __init__(self):
        self._log: dict[str, datetime] = {}
        database.init()

    def can_record(self, name: str) -> bool:
        if name == "Unknown":
            return False
        last_seen = self._log.get(name)
        if last_seen is None:
            return True
        return datetime.now() - last_seen > timedelta(minutes=COOLDOWN_MINUTES)

    def record(self, name: str):
        now = datetime.now()
        self._log[name] = now
        timestamp = now.isoformat()
        print(f"  [ATTENDANCE] {name} recorded at {timestamp}")
        thread = threading.Thread(
            target=database.insert,
            args=(name, timestamp, "present"),
            daemon=True,
        )
        thread.start()
