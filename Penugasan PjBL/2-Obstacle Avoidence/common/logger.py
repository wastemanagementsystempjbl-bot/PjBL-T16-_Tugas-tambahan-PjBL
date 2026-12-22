"""Logger CSV: satu baris per percobaan, termasuk yang gagal."""
from __future__ import annotations

import csv
import os
import time
from typing import Any, Dict


class TrialLogger:
    def __init__(self, name: str, log_dir: str | None = None):
        log_dir = log_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
        os.makedirs(log_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(log_dir, f"{name}_{stamp}.csv")
        self._fields: list[str] | None = None
        self.rows: list[Dict[str, Any]] = []

    def log(self, **row: Any) -> None:
        if self._fields is None:
            self._fields = list(row.keys())
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self._fields).writeheader()
        for k in row:  # kolom baru di tengah jalan tidak boleh hilang
            if k not in self._fields:
                self._fields.append(k)
                self._rewrite()
        self.rows.append(row)
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self._fields, restval="").writerow(row)

    def _rewrite(self) -> None:
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._fields, restval="")
            w.writeheader()
            w.writerows(self.rows)
