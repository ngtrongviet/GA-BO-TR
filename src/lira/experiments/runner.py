"""Config-driven, resumable, parallel experiment runner.

    python -m lira.experiments.runner configs/dev_smoke_capture.yaml --workers 4
    python -m lira.experiments.runner CONFIG --dry-run          # list tasks, write nothing
    python -m lira.experiments.runner CONFIG --max-tasks 5      # calibration run (results are kept)

Guarantees
* A completed task (result file present) is never re-run or overwritten.
* An experiment directory is bound to one config hash (see ExperimentStore).
* Failures are written to ``failed/`` with traceback and counted; they are
  retried only with ``--retry-failed`` (attempts are kept).
* Worker processes use the ``spawn`` start method (portable to Windows) and one
  torch thread each by default.
* Every session (start, end, host, git commit, counts) is appended to sessions.jsonl.
"""
from __future__ import annotations

import argparse
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from lira.experiments.checkpoint import ExperimentStore
from lira.experiments.configs import config_hash, data_root, load_config
from lira.experiments.tasks import Task, build_tasks, execute
from lira.experiments.tracking import format_eta
from lira.utils.logging import get_logger
from lira.utils.provenance import collect_provenance, now_iso


def _init_worker(n_threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    import torch

    torch.set_num_threads(n_threads)


def _safe_execute(task: Task) -> dict[str, Any]:
    try:
        return {"ok": True, **execute(task)}
    except Exception as e:
        return {"ok": False, "task_id": task[0], "task_type": task[1],
                "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}


def _freeze_task_list(store: ExperimentStore, tasks: list[Task], log) -> list[Task]:
    """The task list is fixed at the first launch (tasks.json) and enforced on every resume.

    Solve experiments enumerate frozen-problem files; without this, resuming after more
    files appeared (or a different subsample) would silently change the problem set.
    """
    from lira.datasets.serialization import atomic_write_json, read_json

    path = store.dir / "tasks.json"
    ids = [t[0] for t in tasks]
    if not path.exists():
        atomic_write_json(path, {"task_ids": ids}, indent=0)
        return tasks
    stored = read_json(path)["task_ids"]
    by_id = {t[0]: t for t in tasks}
    missing = [i for i in stored if i not in by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} frozen task(s) can no longer be built (e.g. {missing[:3]}); "
                           f"inputs changed since the first launch of {store.dir.name}")
    extra = len(ids) - len(set(ids) & set(stored))
    if extra:
        log.warning(f"{extra} newly buildable task(s) ignored: task list frozen at first launch")
    return [by_id[i] for i in stored]


def run_experiment(config_path: str, *, workers: int = 1, threads_per_worker: int = 1, max_tasks: int | None = None,
                   dry_run: bool = False, retry_failed: bool = False, root: str | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    h = config_hash(cfg)
    root_dir = data_root() / "raw" if root is None else Path(root)
    log = get_logger("lira.runner")
    if dry_run:
        tasks = build_tasks(cfg, root_dir / cfg["name"])
        log.info(f"[dry-run] {cfg['name']} ({cfg['type']}, hash {h}): {len(tasks)} tasks")
        for t in tasks[:20]:
            log.info(f"  {t[0]}")
        return {"n_tasks": len(tasks)}
    store = ExperimentStore(root_dir, cfg, h)
    log = get_logger("lira.runner", store.dir / "runner.log.jsonl")
    tasks = _freeze_task_list(store, build_tasks(cfg, store.dir), log)
    failed_ids = {p.name.split(".attempt")[0] for p in (store.dir / "failed").glob("*.json")}
    todo = [t for t in tasks if not store.is_done(t[0]) and (retry_failed or t[0] not in failed_ids)]
    if max_tasks is not None:
        todo = todo[:max_tasks]
    n_done0 = len(tasks) - len([t for t in tasks if not store.is_done(t[0])])
    session = {"event": "start", "time": now_iso(), "n_tasks": len(tasks), "n_done": n_done0, "n_todo": len(todo),
               "workers": workers, "provenance": collect_provenance()}
    store.log_session(session)
    log.info(f"{cfg['name']}: {len(tasks)} tasks, {n_done0} done, {len(todo)} to run "
             f"({len(failed_ids)} previously failed{' -> retrying' if retry_failed else ' -> skipped'})")
    t0 = time.perf_counter()
    n_ok = n_fail = 0
    durations: list[float] = []

    def handle(out: dict[str, Any]) -> None:
        nonlocal n_ok, n_fail
        if out.pop("ok"):
            store.save_result(out["task_id"], out)
            n_ok += 1
            durations.append(out.get("wall_time_s", 0.0))
        else:
            store.save_failure(out["task_id"], {**out, "time": now_iso()})
            n_fail += 1
            log.error(f"FAILED {out['task_id']}: {out['error']}")
        done = n_ok + n_fail
        if durations:
            eta = (sum(durations) / len(durations)) * (len(todo) - done) / max(workers, 1)
        else:
            eta = float("nan")
        log.info(f"[{done}/{len(todo)}] {out['task_id']} ok={n_ok} failed={n_fail} eta={format_eta(eta)}")

    if workers <= 1:
        _init_worker(threads_per_worker)
        for t in todo:
            handle(_safe_execute(t))
    else:
        ctx = get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker,
                                 initargs=(threads_per_worker,)) as ex:
            pending = {ex.submit(_safe_execute, t) for t in todo}
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in finished:
                    try:
                        handle(f.result())
                    except Exception as e:  # worker crash (e.g. OOM): record, continue
                        n_fail += 1
                        log.error(f"worker crashed: {e!r}")
    end = {"event": "end", "time": now_iso(), "n_ok": n_ok, "n_failed": n_fail,
           "elapsed_s": time.perf_counter() - t0}
    store.log_session(end)
    log.info(f"done: {n_ok} ok, {n_fail} failed in {format_eta(end['elapsed_s'])}")
    return {"n_tasks": len(tasks), "n_ok": n_ok, "n_failed": n_fail, "dir": str(store.dir)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads-per-worker", type=int, default=1)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--root", default=None, help="results root (default $LIRA_DATA_ROOT/raw)")
    a = ap.parse_args()
    run_experiment(a.config, workers=a.workers, threads_per_worker=a.threads_per_worker, max_tasks=a.max_tasks,
                   dry_run=a.dry_run, retry_failed=a.retry_failed, root=a.root)


if __name__ == "__main__":
    main()
