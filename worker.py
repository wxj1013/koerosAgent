"""Run coordinator-assigned, trusted Python scripts on locally configured projects.

Scripts run with this worker's permissions, not in a sandbox. Their current directory
and KOEROS_RUN_DIR are project/runs/<run_id>; KOEROS_PROJECT_DIR is the project root.
No project files, logs, or artifacts are copied between nodes. References returned to
the coordinator are POSIX paths relative to the worker's local project root.

A script can write KOEROS_RUN_DIR/result.json (at most 64 KiB), e.g.
{"metrics":{"accuracy":0.5},"artifacts":{"model":"model.bin"}}.
Metrics must be finite JSON numbers, not booleans. Artifact values must name existing
regular files under KOEROS_RUN_DIR. The worker rewrites artifact values to project-
relative paths, e.g. runs/<run_id>/model.bin. It reports manifest_error and omits the
manifest fields if validation fails; this does not change the subprocess status.

Completed runs' finish requests are written atomically to the local state directory
before delivery. With the same URL, worker ID and state directory, startup retries
those receipts without re-running scripts. This is not recovery of unfinished runs:
a crash before a receipt is persisted may leave a run assigned on the coordinator.
Use a unique worker ID per active process; the timeout applies to the direct Python
process, not necessarily to other processes started by the script.
"""

import hashlib
import json
import logging
import math
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock, Thread

if __package__:
    from .coordinator_client import CoordinatorClient, CoordinatorError, CoordinatorHTTPError, CoordinatorProtocolError
else:
    from coordinator_client import CoordinatorClient, CoordinatorError, CoordinatorHTTPError, CoordinatorProtocolError


LOG = logging.getLogger(__name__)
DEFAULT_TIMEOUT = 3600
DEFAULT_OUTPUT_LIMIT = 8192
MAX_OUTPUT_LIMIT = 1024 * 1024
MAX_MANIFEST_SIZE = 64 * 1024
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _string_args(value):
    return isinstance(value, list) and all(isinstance(arg, str) and "\x00" not in arg for arg in value)


def _valid_run_id(value):
    return isinstance(value, str) and _RUN_ID.fullmatch(value) and not PureWindowsPath(value).is_reserved()


def _relative_path(value, field):
    if not isinstance(value, str) or not value or any(ord(ch) < 32 for ch in value):
        raise ValueError(f"{field} must be a nonempty relative file path")
    # Interpret both kinds of separators and reject Windows drives and ADS on all hosts.
    parts = value.replace("\\", "/").split("/")
    if any(not part or part in (".", "..") or part.endswith((".", " ")) or ":" in part
           or PureWindowsPath(part).is_reserved() for part in parts):
        raise ValueError(f"{field} must be a relative file path without traversal")
    return Path(*parts)


def _file_under(directory, value, field):
    path = (directory / _relative_path(value, field)).resolve(strict=True)
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError(f"{field} must name an existing file inside {directory}")
    return path


def _positive_number(value):
    return ((type(value) is int and value > 0) or
            (type(value) is float and math.isfinite(value) and value > 0))


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _make_run_dir(project, run_id):
    if project.resolve(strict=True) != project:
        raise ValueError("Configured project root changed")
    root = project / "runs"
    root.mkdir(exist_ok=True)
    if root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Project runs directory must not redirect elsewhere")
    run_dir = root / run_id
    # Atomic across processes sharing a project mount; never reuse a run directory.
    run_dir.mkdir(exist_ok=False)
    return run_dir


def _manifest(run_dir, project):
    path = run_dir / "result.json"
    if not path.exists() and not path.is_symlink():
        return {}
    path = _file_under(run_dir, "result.json", "result manifest")
    with path.open("rb") as stream:
        raw = stream.read(MAX_MANIFEST_SIZE + 1)
    if len(raw) > MAX_MANIFEST_SIZE:
        raise ValueError(f"result.json exceeds {MAX_MANIFEST_SIZE} bytes")
    manifest = json.loads(raw.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("result.json must contain a JSON object")

    result = {}
    if "metrics" in manifest:
        metrics = manifest["metrics"]
        if (not isinstance(metrics, dict) or not all(
                name and (type(value) is int or (type(value) is float and math.isfinite(value)))
                for name, value in metrics.items())):
            raise ValueError("result.json metrics must map nonempty names to finite numbers")
        result["metrics"] = metrics
    if "artifacts" in manifest:
        artifacts = manifest["artifacts"]
        if not isinstance(artifacts, dict) or not all(artifacts):
            raise ValueError("result.json artifacts must map nonempty names to relative file paths")
        result["artifacts"] = {
            name: _file_under(run_dir, path, f"artifact {name!r}").relative_to(project).as_posix()
            for name, path in artifacts.items()
        }
    return result


def _retryable(exc):
    return not isinstance(exc, CoordinatorHTTPError) or exc.retryable


class Worker:
    def __init__(self, client, worker_id, projects, *, slots=1, device=None,
                 state_dir=None, poll_interval=2.0, heartbeat_interval=3.0, secret_env=()):
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("Worker ID must be nonempty")
        if (type(slots) is not int or slots < 1 or not _positive_number(poll_interval)
                or not _positive_number(heartbeat_interval)):
            raise ValueError("Slots, poll interval and heartbeat interval must be positive")
        if not projects:
            raise ValueError("Configure at least one project")
        self.client = client
        self.worker_id = worker_id
        self.projects = {key: Path(path).resolve(strict=True) for key, path in projects.items()}
        if any(not key or not path.is_dir() for key, path in self.projects.items()):
            raise ValueError("Every project needs a nonempty ID and an existing directory")
        identity = hashlib.sha256(f"{client.url}\0{worker_id}".encode()).hexdigest()
        state_root = Path(state_dir) if state_dir is not None else Path.home() / ".koeros-worker"
        self.receipts = state_root.expanduser().resolve() / identity
        self.receipts.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.slots = slots
        self.device = device
        self.poll_interval = poll_interval
        self.heartbeat_interval = heartbeat_interval
        self.secret_env = {name.upper() for name in secret_env} | {"KOEROS_TOKEN", "KOEROS_WORKER_TOKEN", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"}

    def heartbeat(self, running_run_ids=()):
        return self.client.call("heartbeat", worker_id=self.worker_id, projects=sorted(self.projects),
                                slots=self.slots, running_run_ids=sorted(running_run_ids))

    def claim(self):
        lease = self.client.call("claim", worker_id=self.worker_id, projects=sorted(self.projects))
        if lease is not None and (not isinstance(lease, dict) or not isinstance(lease.get("run_id"), str)):
            raise CoordinatorProtocolError("Invalid claim response: expected null or an object with a run_id")
        return lease

    def execute(self, lease):
        """Execute a claim and summarize its result without contacting the coordinator."""
        start = time.monotonic()
        run_id = lease["run_id"]
        spec = lease.get("spec")
        args = spec.get("args", []) if isinstance(spec, dict) else []
        result = {
            "run_id": run_id, "task_id": lease.get("task_id"), "project_id": lease.get("project_id"),
            "worker_id": self.worker_id, "version": lease.get("version"),
            "status": "failed", "args": args if _string_args(args) else [], "exit_code": None,
            "output_path": None, "output_tail": "", "output_truncated": False,
        }
        output_path = None
        try:
            if not _valid_run_id(run_id):
                raise ValueError("Invalid run_id; expected a non-reserved ASCII identifier")
            project_id = lease.get("project_id")
            if not isinstance(project_id, str) or project_id not in self.projects:
                raise ValueError("Run requested an unconfigured project")
            project = self.projects[project_id]
            if not isinstance(spec, dict) or not _string_args(args):
                raise ValueError("spec must be an object and args must be a list of strings without NUL")
            target = spec.get("target_worker")
            if target is not None and target != self.worker_id:
                raise ValueError("Run targeted a different worker")
            timeout = spec.get("timeout", DEFAULT_TIMEOUT)
            if not _positive_number(timeout):
                raise ValueError("timeout must be a finite positive number of seconds")
            output_limit = spec.get("output_limit", DEFAULT_OUTPUT_LIMIT)
            if type(output_limit) is not int or output_limit <= 0:
                raise ValueError("output_limit must be a positive integer")
            output_limit = min(output_limit, MAX_OUTPUT_LIMIT)
            cpu_threads = spec.get("cpu_threads")
            if cpu_threads is not None and (type(cpu_threads) is not int or cpu_threads <= 0):
                raise ValueError("cpu_threads must be a positive integer")
            script = _file_under(project, spec.get("script_path"), "script_path")
            if script.suffix.lower() != ".py":
                raise ValueError("script_path must name a Python (.py) file")
            expected = spec.get("script_sha256")
            if expected is not None:
                if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                    raise ValueError("script_sha256 must be a 64-digit SHA-256 hex value")
                if _sha256(script) != expected.lower():
                    raise ValueError("script_sha256 does not match the local script")
            run_dir = _make_run_dir(project, run_id)
            env = dict(os.environ)
            for key in list(env):
                if key.upper() in self.secret_env:
                    del env[key]
            env.update(KOEROS_PROJECT_DIR=str(project), KOEROS_RUN_DIR=str(run_dir), PYTHONIOENCODING="utf-8")
            if cpu_threads is not None:
                env.update({key: str(cpu_threads) for key in _THREAD_ENV})
            if self.device is not None:
                env["CUDA_VISIBLE_DEVICES"] = self.device
            candidate = run_dir / "output.txt"
            with candidate.open("xb") as output:
                output_path = candidate
                result["output_path"] = candidate.relative_to(project).as_posix()
                process = subprocess.run(
                    [sys.executable, "-u", str(script), *args], cwd=run_dir, env=env,
                    stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                    timeout=timeout, check=False,
                )
            result.update(status="succeeded" if process.returncode == 0 else "failed", exit_code=process.returncode)
            try:
                if run_dir.resolve(strict=True) != run_dir:
                    raise ValueError("Run directory now redirects elsewhere")
                result.update(_manifest(run_dir, project))
            except (OSError, ValueError, RuntimeError) as exc:
                result["manifest_error"] = str(exc)
        except subprocess.TimeoutExpired:
            result.update(status="timed_out", error="Python process exceeded its time limit")
        except (ValueError, OSError, RuntimeError, OverflowError) as exc:
            result["error"] = str(exc)
        if output_path is not None:
            try:
                if output_path.resolve(strict=True) != output_path or not output_path.is_file():
                    raise ValueError("Output path no longer points to the original run directory")
                with output_path.open("rb") as output:
                    size = output.seek(0, os.SEEK_END)
                    output.seek(max(0, size - output_limit))
                    result["output_tail"] = output.read(output_limit).decode("utf-8", errors="replace")
                    result["output_truncated"] = size > output_limit
            except (OSError, ValueError, RuntimeError) as exc:
                result.update(output_error=str(exc), output_path=None)
        result["duration_seconds"] = round(time.monotonic() - start, 3)
        return result

    def execute_and_save(self, lease):
        result = self.execute(lease)
        payload = {"worker_id": self.worker_id, "run_id": lease["run_id"], "result": result}
        # Hash the ID even for invalid run IDs, so a failed validation cannot escape the spool.
        name = hashlib.sha256(json.dumps(payload["run_id"]).encode()).hexdigest()
        receipt = self.receipts / f"{name}.json"
        content = json.dumps(payload, allow_nan=False).encode("utf-8")
        with tempfile.NamedTemporaryFile(dir=self.receipts, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                stream.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(receipt)
        finally:
            temporary.unlink(missing_ok=True)
        _sync_directory(self.receipts)
        return receipt

    def deliver(self, receipt):
        payload = json.loads(receipt.read_text(encoding="utf-8"))
        if self.client.call("finish", **payload) != {}:
            raise CoordinatorProtocolError("Invalid finish response: expected {}")
        receipt.unlink()
        _sync_directory(self.receipts)

    def serve(self, *, heartbeat=True, stop=None, agent_loop=None):
        """Publish heartbeats even if claim, receipt delivery, or training is blocked."""
        stop = stop if stop is not None else Event()
        if not heartbeat:  # Used only by legacy protocol unit doubles.
            return self._serve(None, (), set(), Lock(), stop)
        online = Event()
        active, lock, errors = set(), Lock(), []

        def pulse():
            while not stop.is_set():
                with lock:
                    runs = tuple(active)
                try:
                    self.heartbeat(runs)
                    online.set()
                except CoordinatorError as exc:
                    online.clear()
                    if not _retryable(exc):
                        errors.append(exc)
                        return
                    LOG.warning("Heartbeat failed: %s", exc)
                stop.wait(self.heartbeat_interval)

        thread = Thread(target=pulse, name="koeros-heartbeat", daemon=True)
        thread.start()
        agent_thread = None
        if agent_loop is not None:
            def run_agent():
                try:
                    agent_loop(stop)
                except Exception as exc:
                    errors.append(exc)

            agent_thread = Thread(target=run_agent, name="koeros-agent", daemon=True)
            agent_thread.start()
        try:
            self._serve(online, errors, active, lock, stop)
        finally:
            stop.set()
            thread.join()
            if agent_thread is not None:
                agent_thread.join()

    def _serve(self, online, errors, active, lock, stop):
        """Replay completed receipts before claiming work; poll with bounded backoff."""
        pending = {receipt: (0.0, 1.0) for receipt in self.receipts.glob("*.json")}
        running = {}
        next_claim = 0.0
        claim_delay = 1.0
        with ThreadPoolExecutor(max_workers=self.slots, thread_name_prefix="koeros-worker") as pool:
            while not stop.is_set():
                if errors:
                    raise errors[0]
                for future, run_id in list(running.items()):
                    if future.done():
                        del running[future]
                        with lock:
                            active.discard(run_id)
                        pending[future.result()] = (0.0, 1.0)
                for receipt, (due, delay) in list(pending.items()):
                    if time.monotonic() < due:
                        continue
                    try:
                        self.deliver(receipt)
                    except CoordinatorError as exc:
                        if not _retryable(exc):
                            raise
                        LOG.warning("Finish not acknowledged; retrying %s in %.1fs: %s", receipt.name, delay, exc)
                        pending[receipt] = (time.monotonic() + delay, min(delay * 2, 30))
                    else:
                        del pending[receipt]
                # Don't take more work while disconnected or before replay completes.
                if (not pending and len(running) < self.slots and time.monotonic() >= next_claim
                        and (online is None or online.is_set())):
                    try:
                        lease = self.claim()
                    except CoordinatorError as exc:
                        if not _retryable(exc) and not (online is not None and isinstance(exc, CoordinatorHTTPError) and exc.status == 409):
                            raise
                        LOG.warning("Claim failed; polling again in %.1fs: %s", claim_delay, exc)
                        next_claim = time.monotonic() + claim_delay
                        claim_delay = min(claim_delay * 2, 30)
                    else:
                        claim_delay = 1.0
                        if lease is not None:
                            run_id = lease["run_id"]
                            with lock:
                                active.add(run_id)
                            running[pool.submit(self.execute_and_save, lease)] = run_id
                            continue
                        next_claim = time.monotonic() + self.poll_interval
                time.sleep(min(self.poll_interval, 0.25))


def _sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)



