"""Per-GPU experiment job runner (one process per GPU, e.g. under a process supervisor).

    python -m anvs.jobrunner --gpu 0 [--poll 20] [--once] [--only ID[,ID]] [--pause-file PATH]

Loop:

1. Paused when ``AN_JOBRUNNER_PAUSE=1`` or the flag file ``state/jobrunner.pause`` exists → picks nothing (a job that
   is already running continues). Optional allow-list ``state/jobrunner.only`` (experiment ids separated by commas,
   spaces or newlines; ``#`` comments): while it exists and is non-empty, only those ids are picked (on top of
   ``--only``). Use it to run one specific experiment without unpausing the whole queue.
2. Under an ``fcntl`` lock (``state/experiments.json.lock``) read ``state/experiments.json`` and pick the
   highest-``priority`` experiment with ``status == 'queued'``, ``gpu`` null or equal to this runner's GPU, and an
   existing ``configs/exp/<id>.yaml`` (missing configs are skipped and logged once). Ties: registry order.
   Only ``queued`` is runnable. ``planned`` (registered but not yet released) and every other status (``done``, ``failed``,
   ``pruned``, ``skipped``, unknown values) are never picked; ``planned`` entries are logged once as skipped.
   A config with ``evaluation_only: true`` (or ``runner: {evaluation_only: true}``) is never trained by the runner,
   even when queued: it is run by its own script after its source runs exist (logged once).
3. Waits while the GPU already holds more than ``AN_JOBRUNNER_MAX_USED_MB`` (default 2000) MiB of foreign memory.
4. Claims it (``status: running``, ``run_dir``, ``gpu``, ``started``, ``runner``) and launches
   ``python -m anvs.train --config configs/exp/<id>.yaml [--resume]`` (``--resume`` when ``ckpt_last.pt`` exists), or
   the config's own ``command`` (string or list; also ``runner: {command: ...}``) with placeholders ``{config}``,
   ``{run_dir}``, ``{exp_id}``, ``{gpu}``, ``{resume}``. Environment: ``CUDA_VISIBLE_DEVICES=<gpu>``,
   ``ANVS_GPU``, ``ANVS_RUN_DIR``, ``OMP_NUM_THREADS=1``, ``MKL_NUM_THREADS=1``, ``AN_RUNLOG_STDOUT_ONLY=1``;
   stdout+stderr are appended to ``runs/<id>/log.txt``.
5. On exit: ``done`` if the exit code is 0 (and ``status.json`` is not ``failed``), else ``failed``;
   ``metrics_summary`` ← ``status.json['best']``; ``ended`` set. For a done run, evaluations run for every
   ``eval.cohorts`` entry (``python -m anvs.evaluate --run <run_dir> --cohort <c>``) or the config's
   ``eval_command``, then ``python -m anvs.aggregate``. Results per cohort go to ``eval_status``.
6. Appends milestone/error events to ``state/events.jsonl`` and loops.

On SIGTERM the child's process group is terminated and the experiment is put back to
``queued`` (it resumes from ``ckpt_last.pt`` later). At start-up, experiments left ``running`` by this runner's GPU
(``runner`` field) are re-queued for the same reason.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import yaml

from .runlog import now_iso

PROJECT_ROOT = Path(os.environ.get("AN_ROOT", Path(__file__).resolve().parents[2]))
PY = sys.executable


RUNNABLE_STATUSES = frozenset({"queued"})
#: statuses the runner knows and deliberately leaves alone (anything else is also ignored, but logged as unknown)
KNOWN_STATUSES = frozenset({"queued", "running", "done", "failed", "pruned", "skipped", "planned"})


class Paths:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.state = root / "state"
        self.exps = self.state / "experiments.json"
        self.lock = self.state / "experiments.json.lock"
        self.events = self.state / "events.jsonl"
        self.pause = self.state / "jobrunner.pause"
        self.only = self.state / "jobrunner.only"
        self.configs = root / "configs" / "exp"
        self.runs = root / "runs"


# ---------------------------------------------------------------------------------------------------- state helpers
@contextlib.contextmanager
def locked(p: Paths) -> Iterator[None]:
    p.state.mkdir(parents=True, exist_ok=True)
    with open(p.lock, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def read_exps(p: Paths) -> Dict[str, Any]:
    with open(p.exps, encoding="utf-8") as fh:
        return json.load(fh)


def write_exps(p: Paths, d: Dict[str, Any]) -> None:
    """Atomic write in the registry's own format (indent=1, UTF-8, no trailing newline)."""
    d["updated"] = now_iso()
    tmp = p.exps.with_name(p.exps.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(d, indent=1, ensure_ascii=False))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p.exps)


def update_exp(p: Paths, exp_id: str, **fields: Any) -> Optional[dict]:
    """Locked read-modify-write of one experiment entry; returns the updated entry."""
    with locked(p):
        d = read_exps(p)
        for e in d.get("experiments", []):
            if e.get("id") == exp_id:
                e.update(fields)
                write_exps(p, d)
                return dict(e)
    return None


def event(p: Paths, typ: str, level: str, actor: str, zh: str, en: str) -> None:
    rec = {"ts": now_iso(), "type": typ, "level": level, "actor": actor, "msg_zh": zh, "msg_en": en}
    with open(p.events, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------------------------------- runner
class JobRunner:
    def __init__(self, gpu: int, root: Path = PROJECT_ROOT, poll: float = 20.0, only: Sequence[str] = (),
                 pause_file: Optional[Path] = None, max_used_mb: Optional[int] = None) -> None:
        self.gpu, self.p, self.poll = int(gpu), Paths(root), float(poll)
        self.name = f"an_jobrunner{self.gpu}"
        self.actor = f"jobrunner(gpu{self.gpu})"
        self.only = set(only)
        self.pause_file = pause_file or self.p.pause
        self.max_used_mb = int(max_used_mb if max_used_mb is not None else
                               os.environ.get("AN_JOBRUNNER_MAX_USED_MB", "2000"))
        self.child: Optional[subprocess.Popen] = None
        self.current: Optional[str] = None
        self.stopping = False
        self._said: set = set()

    # -------------------------------------------------------------- utils
    def log(self, msg: str) -> None:
        print(f"[{now_iso()}] [{self.name}] {msg}", flush=True)

    def say_once(self, key: str, msg: str) -> None:
        if key not in self._said:
            self._said.add(key)
            self.log(msg)

    def paused(self) -> bool:
        return os.environ.get("AN_JOBRUNNER_PAUSE", "") == "1" or self.pause_file.exists()

    def gpu_used_mb(self) -> Optional[int]:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i",
                                  str(self.gpu)], capture_output=True, text=True, timeout=20)
            return int(out.stdout.strip().splitlines()[0])
        except Exception:
            return None

    def allowed_ids(self) -> Optional[set]:
        """Ids allowed by ``--only`` and the ``state/jobrunner.only`` file (None = no restriction)."""
        allow: Optional[set] = set(self.only) if self.only else None
        try:
            txt = self.p.only.read_text(encoding="utf-8")
        except OSError:
            return allow
        ids = {x for line in txt.splitlines() for x in line.split("#", 1)[0].replace(",", " ").split()}
        if not ids:
            return allow
        return ids if allow is None else (allow & ids)

    def cfg_path(self, exp_id: str) -> Path:
        return self.p.configs / f"{exp_id}.yaml"

    def run_dir(self, exp_id: str, cfg: Dict[str, Any]) -> Path:
        return self.p.runs / str(cfg.get("run_id") or exp_id)

    def base_env(self, run_dir: Path) -> Dict[str, str]:
        env = dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES=str(self.gpu), ANVS_GPU=str(self.gpu), ANVS_RUN_DIR=str(run_dir),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1",
                   AN_RUNLOG_STDOUT_ONLY="1", AN_ROOT=str(self.p.root))
        env.pop("AN_JOBRUNNER_PAUSE", None)
        return env

    @staticmethod
    def _fmt(cmd: Any, **kw: str) -> List[str]:
        if isinstance(cmd, str):
            return [a.format(**kw) for a in shlex.split(cmd)]
        return [str(a).format(**kw) for a in cmd]

    # -------------------------------------------------------------- lifecycle
    def recover(self) -> None:
        """Re-queue experiments this runner left in 'running' (killed runner / container restart)."""
        with locked(self.p):
            d = read_exps(self.p)
            changed = []
            for e in d.get("experiments", []):
                if e.get("status") == "running" and e.get("runner") == self.name:
                    e["status"] = "queued"
                    changed.append(e["id"])
            if changed:
                write_exps(self.p, d)
        for c in changed:
            self.log(f"re-queued interrupted experiment {c}")

    def pick(self) -> Optional[Dict[str, Any]]:
        """Claim the best candidate under the lock; returns the claimed entry or None."""
        with locked(self.p):
            d = read_exps(self.p)
            cands = []
            allow = self.allowed_ids()
            for i, e in enumerate(d.get("experiments", [])):
                st = e.get("status")
                if st not in RUNNABLE_STATUSES:
                    if st == "planned":
                        self.say_once(f"planned:{e.get('id')}", f"skip {e.get('id')}: status 'planned' (not released)")
                    elif st not in KNOWN_STATUSES:
                        self.say_once(f"unknown:{e.get('id')}:{st}", f"skip {e.get('id')}: unknown status {st!r}")
                    continue
                if allow is not None and e.get("id") not in allow:
                    continue
                if e.get("gpu") not in (None, self.gpu):
                    continue
                if not self.cfg_path(e["id"]).exists():
                    self.say_once(f"nocfg:{e['id']}", f"skip {e['id']}: {self.cfg_path(e['id'])} does not exist")
                    continue
                if self._evaluation_only(e["id"]):
                    self.say_once(f"evalonly:{e['id']}", f"skip {e['id']}: evaluation-only config (run its script)")
                    continue
                cands.append((-float(e.get("priority") or 0), i, e))
            if not cands:
                return None
            cands.sort(key=lambda t: (t[0], t[1]))
            e = cands[0][2]
            try:
                with open(self.cfg_path(e["id"]), encoding="utf-8") as fh:
                    cfg = yaml.safe_load(fh) or {}
            except Exception as ex:
                self.say_once(f"badcfg:{e['id']}", f"skip {e['id']}: cannot read config ({ex!r})")
                return None
            rd = self.run_dir(e["id"], cfg)
            e.update(status="running", run_dir=str(rd), gpu=self.gpu, started=now_iso(), ended=None,
                     runner=self.name)
            write_exps(self.p, d)
            return dict(e)

    def _evaluation_only(self, exp_id: str) -> bool:
        try:
            with open(self.cfg_path(exp_id), encoding="utf-8") as fh:
                c = yaml.safe_load(fh) or {}
        except Exception:
            return False
        return bool(c.get("evaluation_only") or (c.get("runner") or {}).get("evaluation_only"))

    def run_one(self, e: Dict[str, Any]) -> str:
        exp_id = e["id"]
        cfgp = self.cfg_path(exp_id)
        from .train import load_config

        cfg = load_config(cfgp)
        rd = Path(e["run_dir"])
        rd.mkdir(parents=True, exist_ok=True)
        resume = (rd / "ckpt_last.pt").exists()
        custom = cfg.get("command") or (cfg.get("runner") or {}).get("command")
        kw = dict(config=str(cfgp), run_dir=str(rd), exp_id=exp_id, gpu=str(self.gpu),
                  resume="--resume" if resume else "")
        if custom:
            cmd = [a for a in self._fmt(custom, **kw) if a != ""]
        else:
            cmd = [PY, "-u", "-m", "anvs.train", "--config", str(cfgp)] + (["--resume"] if resume else [])
        self.log(f"start {exp_id}: {' '.join(cmd)}")
        event(self.p, "info", "info", self.actor, f"Started {exp_id} on GPU {self.gpu}{' (resume)' if resume else ''}",
              f"Started {exp_id} on GPU {self.gpu}{' (resume)' if resume else ''}")
        self.current = exp_id
        with open(rd / "log.txt", "a", encoding="utf-8") as lf:
            lf.write(f"[{now_iso()}] [{self.name}] $ {' '.join(cmd)}\n")
            lf.flush()
            self.child = subprocess.Popen(cmd, cwd=str(self.p.root), env=self.base_env(rd), stdout=lf,
                                          stderr=subprocess.STDOUT, start_new_session=True)
            rc = self.child.wait()
        self.child = None
        if self.stopping:
            update_exp(self.p, exp_id, status="queued")
            event(self.p, "warn", "warn", self.actor, f"{exp_id} interrupted; re-queued", f"{exp_id} interrupted; re-queued")
            self.current = None
            return "interrupted"
        st = self._status(rd)
        ok = rc == 0 and st.get("state") != "failed"
        best = st.get("best") if isinstance(st.get("best"), dict) else {}
        update_exp(self.p, exp_id, status="done" if ok else "failed", ended=now_iso(), metrics_summary=best or {},
                   exit_code=rc)
        self.current = None
        if not ok:
            self.log(f"{exp_id} failed (exit {rc})")
            event(self.p, "error", "error", self.actor, f"{exp_id} training failed (exit {rc}); see {rd}/log.txt",
                  f"{exp_id} training failed (exit {rc}); see {rd}/log.txt")
            return "failed"
        self.log(f"{exp_id} done; best={best}")
        event(self.p, "milestone", "info", self.actor, f"{exp_id} training done: {self._fmt_best(best)}",
              f"{exp_id} training done: {self._fmt_best(best)}")
        self.evaluate(exp_id, cfg, rd)
        return "done"

    @staticmethod
    def _fmt_best(best: Dict[str, Any]) -> str:
        items = [f"{k}={v:.4f}" for k, v in best.items() if isinstance(v, (int, float)) and k != "epoch"]
        return ", ".join(items[:4]) or "—"

    @staticmethod
    def _status(rd: Path) -> Dict[str, Any]:
        try:
            with open(rd / "status.json", encoding="utf-8") as fh:
                d = json.load(fh)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _run_logged(self, cmd: List[str], rd: Path, logname: str) -> int:
        (rd / "eval").mkdir(parents=True, exist_ok=True)
        with open(rd / "eval" / logname, "a", encoding="utf-8") as lf:
            lf.write(f"[{now_iso()}] $ {' '.join(cmd)}\n")
            lf.flush()
            self.child = subprocess.Popen(cmd, cwd=str(self.p.root), env=self.base_env(rd), stdout=lf,
                                          stderr=subprocess.STDOUT, start_new_session=True)
            rc = self.child.wait()
            self.child = None
        return rc

    def evaluate(self, exp_id: str, cfg: Dict[str, Any], rd: Path) -> None:
        status: Dict[str, str] = {}
        ecmd = cfg.get("eval_command") or (cfg.get("runner") or {}).get("eval_command")
        if (cfg.get("runner") or {}).get("skip_eval"):
            ecmd, targets = None, []
        elif ecmd:
            kw = dict(config=str(self.cfg_path(exp_id)), run_dir=str(rd), exp_id=exp_id, gpu=str(self.gpu), resume="")
            rc = self._run_logged(self._fmt(ecmd, **kw), rd, "eval_log.txt")
            status["eval_command"] = "ok" if rc == 0 else f"failed({rc})"
            targets = []
        else:
            targets = list((cfg.get("eval") or {}).get("cohorts") or [])
        for c in targets:
            if self.stopping:
                break
            rc = self._run_logged([PY, "-u", "-m", "anvs.evaluate", "--run", str(rd), "--cohort", str(c)], rd,
                                  "eval_log.txt")
            status[str(c)] = "ok" if rc == 0 else f"failed({rc})"
        rc = self._run_logged([PY, "-u", "-m", "anvs.aggregate"], rd, "eval_log.txt")
        status["aggregate"] = "ok" if rc == 0 else f"failed({rc})"
        update_exp(self.p, exp_id, eval_status=status)
        bad = {k: v for k, v in status.items() if v != "ok"}
        if bad:
            event(self.p, "warn", "warn", self.actor, f"{exp_id} evaluation issues: {bad}",
                  f"{exp_id} evaluation issues: {bad}")
        else:
            event(self.p, "milestone", "info", self.actor, f"{exp_id} evaluation + aggregation done ({', '.join(status)})",
                  f"{exp_id} evaluation + aggregation done ({', '.join(status)})")

    # -------------------------------------------------------------- loop
    def handle_signal(self, signum: int, frame: Any) -> None:
        self.stopping = True
        self.log(f"signal {signum}: stopping")
        if self.child is not None and self.child.poll() is None:
            try:
                os.killpg(self.child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def loop(self, once: bool = False) -> int:
        signal.signal(signal.SIGTERM, self.handle_signal)
        signal.signal(signal.SIGINT, self.handle_signal)
        self.log(f"started (root={self.p.root}, pause file={self.pause_file}, poll={self.poll}s)")
        try:
            self.recover()
        except (OSError, ValueError) as ex:
            self.log(f"recover skipped: {ex!r}")
        while not self.stopping:
            if self.paused():
                self.say_once("paused", "paused (flag file or AN_JOBRUNNER_PAUSE=1); not picking new jobs")
                if once:
                    return 0
                self._sleep()
                continue
            self._said.discard("paused")
            used = self.gpu_used_mb()
            if used is not None and used > self.max_used_mb:
                self.say_once(f"busy:{used // 1000}", f"GPU {self.gpu} busy ({used} MiB used); waiting")
                if once:
                    return 0
                self._sleep()
                continue
            try:
                e = self.pick()
            except (OSError, ValueError) as ex:
                self.log(f"cannot read registry: {ex!r}")
                e = None
            if e is None:
                self.say_once("idle", "no runnable queued experiment; waiting")
                if once:
                    return 0
                self._sleep()
                continue
            self._said.discard("idle")
            try:
                self.run_one(e)
            except Exception as ex:  # never die: mark failed and continue
                self.log(f"runner error on {e['id']}: {ex!r}")
                update_exp(self.p, e["id"], status="failed", ended=now_iso())
                event(self.p, "error", "error", self.actor, f"Job runner error on {e['id']}: {ex!r}",
                      f"Job runner error on {e['id']}: {ex!r}")
            if once:
                return 0
        self.log("stopped")
        return 0

    def _sleep(self) -> None:
        end = time.time() + self.poll
        while time.time() < end and not self.stopping:
            time.sleep(1.0)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Per-GPU experiment job runner")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--root", default=str(PROJECT_ROOT))
    ap.add_argument("--poll", type=float, default=20.0)
    ap.add_argument("--once", action="store_true", help="process at most one job, then exit")
    ap.add_argument("--only", default="", help="comma-separated experiment ids allowed (testing)")
    ap.add_argument("--pause-file", default=None, help="override the pause flag file (testing)")
    ap.add_argument("--max-used-mb", type=int, default=None)
    a = ap.parse_args(argv)
    r = JobRunner(a.gpu, Path(a.root), a.poll, [x for x in a.only.split(",") if x],
                  Path(a.pause_file) if a.pause_file else None, a.max_used_mb)
    return r.loop(once=a.once)


if __name__ == "__main__":
    sys.exit(main())
