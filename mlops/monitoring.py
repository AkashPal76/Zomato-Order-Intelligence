"""Process-local metrics; one line per prediction attempt, without request data."""

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
import numpy as np


class Metrics:
    def __init__(self):
        self.total = self.errors = 0
        self.flags = deque(maxlen=100)
        self.latency = deque(maxlen=10000)
        self.lock = Lock()
        self.path = Path("logs/predictions.jsonl")
        self.path.parent.mkdir(exist_ok=True)

    def record(self, endpoint, version, prediction, confidence, ms, status):
        row = dict(
            timestamp=datetime.now(timezone.utc).isoformat(),
            endpoint=endpoint,
            model_version=version,
            prediction=prediction,
            confidence=confidence,
            latency_ms=round(ms, 4),
            status=status,
        )
        with self.lock:
            self.total += 1
            self.errors += int(status >= 400)
            if endpoint == "/predict/cancel-risk" and status == 200:
                self.flags.append(prediction["flag"])
            self.latency.append(ms)
            with self.path.open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")

    def snapshot(self):
        with self.lock:
            return dict(
                total_predictions=self.total,
                total_errors=self.errors,
                flag_share_last_100=sum(self.flags) / max(1, len(self.flags)),
                latency_ms=dict(
                    zip(
                        ["P50", "P95", "P99"],
                        np.percentile(list(self.latency) or [0], [50, 95, 99]).tolist(),
                    )
                ),
            )
