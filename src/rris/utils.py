"""Small shared helpers: run configs, timing, CSV output."""
import json
import os
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_dict(obj):
    if is_dataclass(obj):
        return {k: to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj


class RunLogger:
    """results/ run directory with config + metrics + timing log."""

    def __init__(self, root: str, run_id: str, config: dict):
        self.dir = os.path.join(root, run_id)
        os.makedirs(self.dir, exist_ok=True)
        self.config = dict(config)
        self.config["run_id"] = run_id
        self.config["created_utc"] = now_utc()
        with open(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump(to_dict(self.config), f, indent=2, default=str)
        self.log_lines = []

    def log(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self.log_lines.append(line)
        print(line, flush=True)

    def save_log(self):
        with open(os.path.join(self.dir, "run.log"), "w") as f:
            f.write("\n".join(self.log_lines) + "\n")

    def save_json(self, name: str, payload):
        with open(os.path.join(self.dir, name), "w") as f:
            json.dump(to_dict(payload), f, indent=2, default=str)

    def save_csv(self, name: str, payload):
        import pandas as pd

        if isinstance(payload, pd.DataFrame):
            payload.to_csv(os.path.join(self.dir, name), index=False)
        else:  # list of dicts
            pd.DataFrame(payload).to_csv(os.path.join(self.dir, name), index=False)
