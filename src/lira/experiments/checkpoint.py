"""Never-overwrite result store for one experiment directory.

Layout::

    <root>/<name>/manifest.json          config, config hash, provenance at creation
    <root>/<name>/sessions.jsonl         one line per runner invocation (start/end/host/counts)
    <root>/<name>/results/<task>.json    one file per completed task (written atomically)
    <root>/<name>/failed/<task>.json     traceback of failed attempts (kept; never silently dropped)
    <root>/<name>/frozen/fp-*.json       frozen problems (capture experiments)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lira.datasets.serialization import atomic_write_json, read_json
from lira.utils.provenance import collect_provenance, now_iso


class ExperimentStore:
    def __init__(self, root: Path, cfg: dict[str, Any], cfg_hash: str):
        self.dir = Path(root) / cfg["name"]
        self.cfg, self.cfg_hash = cfg, cfg_hash
        for sub in ("results", "failed", "frozen"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        man = self.dir / "manifest.json"
        if man.exists():
            old = read_json(man)
            if old["config_hash"] != cfg_hash:
                raise RuntimeError(
                    f"experiment directory {self.dir} already holds results for a different configuration "
                    f"(hash {old['config_hash']} != {cfg_hash}).  Results are never overwritten: "
                    f"choose a new experiment name.")
        else:
            atomic_write_json(man, {"config": cfg, "config_hash": cfg_hash, "created": now_iso(),
                                    "provenance": collect_provenance()}, indent=1)

    def result_path(self, task_id: str) -> Path:
        return self.dir / "results" / f"{task_id}.json"

    def is_done(self, task_id: str) -> bool:
        return self.result_path(task_id).exists()

    def save_result(self, task_id: str, obj: Any) -> Path:
        return atomic_write_json(self.result_path(task_id), obj)

    def save_failure(self, task_id: str, obj: Any) -> Path:
        n = len(list((self.dir / "failed").glob(f"{task_id}*.json")))
        return atomic_write_json(self.dir / "failed" / f"{task_id}.attempt{n + 1}.json", obj, indent=1)

    def log_session(self, entry: dict[str, Any]) -> None:
        with open(self.dir / "sessions.jsonl", "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def completed(self) -> list[Path]:
        return sorted((self.dir / "results").glob("*.json"))
