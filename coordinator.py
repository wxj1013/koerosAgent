"""Durable HTTP coordinator for one main Agent and multiple workers.

Keep the SQLite file on the coordinator host's local disk, not a network drive.
Other processes connect via HTTP. Only one main Agent may perform task
checkpoints; revisions guard stale writes, not Agent ownership. Claimed runs
remain assigned across restarts; this protocol does not provide worker leases.
Use a TLS reverse proxy or a private tunnel if clients connect over an untrusted
network: the HTTP listener itself does not encrypt the bearer token.

Load returns current content/criteria and the immutable initial values. An
update with no criteria keeps the current criteria; explicit null clears it.
Agent checkpoints may include a state object, stored separately from history.
Run expectation compares spec.criteria with result.metrics at finish, and is
independent of the worker's execution outcome.

POST /heartbeat accepts {worker_id, projects, slots, running_run_ids} and
returns {}. Both lists contain nonempty ID strings, and slots is a nonnegative
integer. Reported projects and running IDs are telemetry, not routing inputs or
proof of run ownership. POST /workers accepts {} and returns records sorted by
worker_id, each with these exact fields:
  worker_id: string; online: boolean; status: "offline", "idle", or "busy";
  last_seen: Unix seconds (UTC), or null if no heartbeat has been received;
  projects: configured project ID list (empty in standalone mode);
  slots: last reported slot count, or 0 if no heartbeat has been received;
  reported_projects, reported_running_run_ids: last reported ID lists (or []);
  active_runs: coordinator-assigned unfinished runs, in queue order, each with
    run_id, task_id, project_id, and elapsed_seconds since claim (null for legacy
    runs without a claim timestamp).
A fresh heartbeat is less than heartbeat_ttl seconds old on the coordinator's
clock. An online worker is busy iff it has active runs, otherwise idle. Offline
workers can still have active runs; heartbeats never release or reassign them.

In configured mode, unregistered workers and requests for unpermitted projects
are forbidden (403); a claim without a fresh heartbeat returns 409. A finish
still requires ownership, but does not require a fresh heartbeat. In standalone
mode (workers=None), no worker allowlist or heartbeat gate is applied and
monitoring includes workers that have heartbeated or have an active claim.
If worker_tokens are configured, heartbeat, claim, finish and agent_* operations
require the worker's own bearer token. All other operations require the
coordinator token. Wrong credentials return 401; a valid worker
credential used with another worker_id returns 403. Without worker_tokens the
coordinator token is shared; worker IDs alone are not separate credentials.
"""

from collections import defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from hashlib import sha256
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
import sqlite3
import time
import uuid


_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    content TEXT NOT NULL,
    initial_content TEXT NOT NULL,
    initial_criteria TEXT,
    criteria TEXT,
    history TEXT NOT NULL DEFAULT '[]',
    state TEXT NOT NULL DEFAULT '{}',
    version INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'ready' CHECK (status IN ('ready', 'waiting', 'done')),
    revision INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    type TEXT NOT NULL,
    content TEXT NOT NULL,
    version INTEGER,
    criteria TEXT
);
CREATE INDEX IF NOT EXISTS events_task ON events(task_id, id);
CREATE TABLE IF NOT EXISTS runs (
    seq INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE,
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    project_id TEXT NOT NULL,
    spec TEXT NOT NULL,
    version INTEGER NOT NULL,
    target_worker TEXT,
    worker_id TEXT,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'finished')),
    claimed_at REAL,
    result TEXT,
    expectation TEXT NOT NULL DEFAULT 'unknown' CHECK (expectation IN ('met', 'not_met', 'unknown'))
);
CREATE INDEX IF NOT EXISTS runs_task ON runs(task_id, seq);
CREATE INDEX IF NOT EXISTS runs_claim ON runs(project_id, status, seq);
CREATE INDEX IF NOT EXISTS runs_active ON runs(seq) WHERE status = 'running';
CREATE TABLE IF NOT EXISTS worker_heartbeats (
    worker_id TEXT PRIMARY KEY,
    last_seen REAL NOT NULL,
    reported_projects TEXT NOT NULL,
    slots INTEGER NOT NULL,
    reported_running_run_ids TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_claims (
    claim_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    worker_id TEXT NOT NULL,
    claimed_at REAL NOT NULL,
    released_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS agent_active_task ON agent_claims(task_id) WHERE released_at IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS agent_active_worker ON agent_claims(worker_id) WHERE released_at IS NULL;
CREATE TABLE IF NOT EXISTS task_reports (
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    revision INTEGER NOT NULL,
    report TEXT NOT NULL,
    PRIMARY KEY (task_id, revision)
);
"""
_AGENT_OPERATIONS = frozenset({"agent_claim", "agent_release", "agent_load", "agent_save", "agent_submit", "agent_runs"})
_WORKER_OPERATIONS = frozenset({"heartbeat", "claim", "finish"}) | _AGENT_OPERATIONS
_OPERATIONS = _WORKER_OPERATIONS | {"create", "update", "tasks", "load", "save", "submit", "runs", "workers"}
_MAX_BODY = 16 * 1024 * 1024


class APIError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _dumps(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _loads(value):
    return json.loads(value)


def _required(body, name):
    if name not in body:
        raise APIError(400, f"missing {name}")
    return body[name]


def _text(body, name, *, identifier=False):
    value = _required(body, name)
    if not isinstance(value, str) or (identifier and not value):
        raise APIError(400, f"{name} must be {'a nonempty' if identifier else 'a'} string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise APIError(400, f"{name} must be valid Unicode") from exc
    return value


def _identifiers(body, name):
    values = _required(body, name)
    if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
        raise APIError(400, f"{name} must be a list of nonempty strings")
    try:
        for value in values:
            value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise APIError(400, f"{name} must be valid Unicode") from exc
    return values


def _integer(value, name, minimum=0):
    if type(value) is not int or not minimum <= value <= (1 << 63) - 1:
        raise APIError(400, f"{name} must be an integer >= {minimum} within SQLite range")
    return value


def _finite_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _valid_criteria(value):
    return isinstance(value, dict) and set(value) == {"metric", "threshold", "comparison"} \
        and isinstance(value["metric"], str) and bool(value["metric"].strip()) \
        and _finite_number(value["threshold"]) and value["comparison"] in ("gte", "lte")


def _criteria(body):
    value = body.get("criteria")
    if value is not None and not _valid_criteria(value):
        raise APIError(400, "criteria must be null or {metric, threshold, comparison: gte|lte}")
    return value


def _reject_constant(value):
    raise ValueError(f"not a JSON number: {value}")


def _expectation(spec, result):
    criteria = spec.get("criteria") if isinstance(spec, dict) else None
    metrics = result.get("metrics") if isinstance(result, dict) else None
    if not _valid_criteria(criteria) or not isinstance(metrics, dict):
        return "unknown"
    actual = metrics.get(criteria["metric"])
    if not _finite_number(actual):
        return "unknown"
    threshold = criteria["threshold"]
    met = actual >= threshold if criteria["comparison"] == "gte" else actual <= threshold
    return "met" if met else "not_met"


def _run_record(row):
    return {
        "run_id": row["run_id"], "task_id": row["task_id"], "project_id": row["project_id"],
        "status": row["status"], "spec": _loads(row["spec"]), "version": row["version"],
        "result": None if row["result"] is None else _loads(row["result"]),
        "worker_id": row["worker_id"], "expectation": row["expectation"],
    }


class Coordinator:
    def __init__(self, db, workers=None, heartbeat_ttl=15, clock=time.time):
        self.db = os.fspath(db)
        if not self.db or self.db == ":memory:":
            raise ValueError("the coordinator requires a persistent local SQLite file")
        if not _finite_number(heartbeat_ttl) or heartbeat_ttl <= 0:
            raise ValueError("heartbeat_ttl must be a positive finite number of seconds")
        if not callable(clock):
            raise ValueError("clock must be a callable returning Unix seconds")
        self._heartbeat_ttl = heartbeat_ttl
        self._clock = clock
        self._configured_workers = None
        if workers is not None:
            if not isinstance(workers, Mapping):
                raise ValueError("workers must be a mapping of worker IDs to project ID lists")
            try:
                self._configured_workers = {
                    _text({"worker_id": worker_id}, "worker_id", identifier=True):
                    tuple(dict.fromkeys(_identifiers({"projects": projects}, "projects")))
                    for worker_id, projects in workers.items()
                }
            except APIError as exc:
                raise ValueError(str(exc)) from exc
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            with conn:
                conn.executescript(_SCHEMA)
                if not any(row["name"] == "claimed_at" for row in conn.execute("PRAGMA table_info(runs)")):
                    conn.execute("ALTER TABLE runs ADD COLUMN claimed_at REAL")

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db, timeout=10, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA synchronous = FULL")
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _transaction(self, *, write=False):
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            with conn:
                yield conn

    def dispatch(self, operation, body):
        if operation not in _OPERATIONS:
            raise APIError(404, "unknown operation")
        if not isinstance(body, dict):
            raise APIError(400, "request body must be a JSON object")
        if operation in _AGENT_OPERATIONS - {"agent_claim", "agent_release"}:
            return getattr(self, operation.removeprefix("agent_"))(body, agent=True)
        return getattr(self, operation)(body)

    def agent_claim(self, body):
        worker_id = _text(body, "worker_id", identifier=True)
        projects = set(_identifiers(body, "projects"))
        self._check_worker_projects(worker_id, projects)
        with self._transaction(write=True) as conn:
            now = self._clock()
            heartbeat = conn.execute("SELECT last_seen FROM worker_heartbeats WHERE worker_id = ?",
                                     (worker_id,)).fetchone()
            if heartbeat is None or not self._online(now, heartbeat["last_seen"]):
                raise APIError(409, "worker must send a fresh heartbeat before claiming")
            # Polling again after a lost response returns the existing claim.
            claim = conn.execute("""
                SELECT agent_claims.claim_id, tasks.task_id, tasks.project_id
                FROM agent_claims JOIN tasks USING (task_id)
                WHERE worker_id = ? AND released_at IS NULL
            """, (worker_id,)).fetchone()
            if claim is not None:
                return dict(claim) if claim["project_id"] in projects else None
            candidates = conn.execute("""
                SELECT task_id, project_id FROM tasks
                WHERE NOT EXISTS (SELECT 1 FROM agent_claims
                                  WHERE agent_claims.task_id = tasks.task_id AND released_at IS NULL)
                  AND (status = 'ready' OR (EXISTS (SELECT 1 FROM events WHERE events.task_id = tasks.task_id)
                       AND NOT EXISTS (SELECT 1 FROM runs WHERE runs.task_id = tasks.task_id
                                       AND runs.status != 'finished')))
                ORDER BY tasks.rowid
            """)
            task = next((row for row in candidates if row["project_id"] in projects), None)
            if task is None:
                return None
            claim_id = uuid.uuid4().hex
            conn.execute("INSERT INTO agent_claims VALUES (?, ?, ?, ?, NULL)",
                         (claim_id, task["task_id"], worker_id, now))
            return {**dict(task), "claim_id": claim_id}

    def _agent_claim(self, conn, body, task_id, *, released=False):
        worker_id = _text(body, "worker_id", identifier=True)
        claim_id = _text(body, "claim_id", identifier=True)
        claim = conn.execute("SELECT * FROM agent_claims WHERE claim_id = ? AND task_id = ? AND worker_id = ?",
                             (claim_id, task_id, worker_id)).fetchone()
        if claim is None or (not released and claim["released_at"] is not None):
            raise APIError(409, "task is not claimed by this worker")
        self._check_worker_projects(worker_id, (self._task(conn, task_id)["project_id"],))
        return claim

    def agent_release(self, body):
        task_id = _text(body, "task_id", identifier=True)
        with self._transaction(write=True) as conn:
            claim = self._agent_claim(conn, body, task_id, released=True)
            conn.execute("UPDATE agent_claims SET released_at = ? WHERE claim_id = ? AND released_at IS NULL",
                         (self._clock(), claim["claim_id"]))
        return {}

    @staticmethod
    def _task(conn, task_id):
        row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            raise APIError(404, "task not found")
        return row

    def create(self, body):
        project_id = _text(body, "project_id", identifier=True)
        content = _text(body, "content")
        criteria = _dumps(_criteria(body))
        task_id = str(uuid.uuid4())
        with self._transaction(write=True) as conn:
            conn.execute("""
                INSERT INTO tasks(task_id, project_id, content, initial_content, criteria, initial_criteria)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (task_id, project_id, content, content, criteria, criteria))
        return {"task_id": task_id}

    def update(self, body):
        task_id = _text(body, "task_id", identifier=True)
        content = _text(body, "content")
        criteria = _dumps(_criteria(body)) if "criteria" in body else None
        with self._transaction(write=True) as conn:
            version = self._task(conn, task_id)["version"] + 1
            conn.execute("UPDATE tasks SET content = ?, version = ?, criteria = COALESCE(?, criteria) WHERE task_id = ?",
                         (content, version, criteria, task_id))
            conn.execute("INSERT INTO events(task_id, type, content, version, criteria) VALUES (?, ?, ?, ?, ?)",
                         (task_id, "user.updated", _dumps(content), version, criteria))
        return {}

    def tasks(self, body):
        with self._transaction() as conn:
            return [row["task_id"] for row in conn.execute("""
                SELECT task_id FROM tasks
                WHERE status = 'ready' OR EXISTS (SELECT 1 FROM events WHERE events.task_id = tasks.task_id)
                ORDER BY tasks.rowid
            """)]

    def load(self, body, *, agent=False):
        task_id = _text(body, "task_id", identifier=True)
        with self._transaction() as conn:
            if agent:
                self._agent_claim(conn, body, task_id)
            task = self._task(conn, task_id)
            events = []
            for row in conn.execute("SELECT * FROM events WHERE task_id = ? ORDER BY id", (task_id,)):
                event = {"id": row["id"], "type": row["type"], "content": _loads(row["content"])}
                if row["version"] is not None:
                    event["version"] = row["version"]
                if row["criteria"] is not None:
                    event["criteria"] = _loads(row["criteria"])
                events.append(event)
            return {
                "task_id": task_id, "project_id": task["project_id"], "content": task["content"],
                "initial_content": task["initial_content"], "criteria": _loads(task["criteria"]),
                "initial_criteria": _loads(task["initial_criteria"]),
                "history": _loads(task["history"]), "state": _loads(task["state"]),
                "version": task["version"], "status": task["status"], "events": events,
                "reports": [_loads(row["report"]) for row in conn.execute(
                    "SELECT report FROM task_reports WHERE task_id = ? ORDER BY revision", (task_id,))],
                "revision": task["revision"],
            }

    def save(self, body, *, agent=False):
        task_id = _text(body, "task_id", identifier=True)
        history = _required(body, "history")
        revision = _integer(_required(body, "revision"), "revision")
        event_ids = _required(body, "event_ids")
        status = _required(body, "status")
        if not isinstance(history, list):
            raise APIError(400, "history must be a list")
        if not isinstance(event_ids, list):
            raise APIError(400, "event_ids must be a list")
        event_ids = {_integer(event_id, "event id", minimum=1) for event_id in event_ids}
        if status not in ("ready", "waiting", "done"):
            raise APIError(400, "invalid task status")
        state = body.get("state", {})
        if not isinstance(state, dict):
            raise APIError(400, "state must be an object")
        with self._transaction(write=True) as conn:
            if agent:
                claim = self._agent_claim(conn, body, task_id)
            updated = conn.execute("""
                UPDATE tasks SET history = ?, state = COALESCE(?, state), status = ?, revision = revision + 1
                WHERE task_id = ? AND revision = ?
            """, (_dumps(history), _dumps(state) if "state" in body else None, status, task_id, revision))
            if not updated.rowcount:
                self._task(conn, task_id)
                raise APIError(409, "task revision conflict")
            conn.executemany("DELETE FROM events WHERE task_id = ? AND id = ?",
                             ((task_id, event_id) for event_id in event_ids))
            final = state.get("final")
            if agent and status == "done" and isinstance(final, dict) and "objective" in final:
                now = self._clock()
                started = conn.execute("SELECT MIN(claimed_at) FROM agent_claims WHERE task_id = ?",
                                       (task_id,)).fetchone()[0]
                report = {**final, "worker_id": claim["worker_id"], "claim_id": claim["claim_id"],
                          "reported_at": now, "elapsed_since_first_claim_seconds": max(0, now - started)}
                conn.execute("INSERT INTO task_reports VALUES (?, ?, ?)", (task_id, revision + 1, _dumps(report)))
            if agent and status in ("waiting", "done"):
                conn.execute("UPDATE agent_claims SET released_at = ? WHERE claim_id = ?",
                             (self._clock(), claim["claim_id"]))
        return {}

    def submit(self, body, *, agent=False):
        task_id = _text(body, "task_id", identifier=True)
        project_id = _text(body, "project_id", identifier=True)
        run_id = _text(body, "run_id", identifier=True)
        spec = _required(body, "spec")
        version = _integer(_required(body, "version"), "version")
        # Arbitrary JSON is retained; only a nonempty string is a worker route.
        target = spec.get("target_worker") if isinstance(spec, dict) else None
        target = _dumps(target) if isinstance(target, str) and target else None
        with self._transaction(write=True) as conn:
            if agent:
                self._agent_claim(conn, body, task_id)
            if self._task(conn, task_id)["project_id"] != project_id:
                raise APIError(409, "project does not match task")
            previous = conn.execute("SELECT task_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if previous is not None:
                if previous["task_id"] != task_id:
                    raise APIError(409, "run ID belongs to another task")
            else:
                conn.execute("""
                    INSERT INTO runs(run_id, task_id, project_id, spec, version, target_worker)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (run_id, task_id, project_id, _dumps(spec), version, target))
        return {"run_id": run_id}

    def _check_worker_projects(self, worker_id, projects=()):
        if self._configured_workers is None:
            return
        permitted = self._configured_workers.get(worker_id)
        if permitted is None:
            raise APIError(403, "worker is not configured")
        if not set(projects).issubset(permitted):
            raise APIError(403, "worker is not permitted for the requested project(s)")

    def _online(self, now, last_seen):
        return last_seen is not None and now - last_seen < self._heartbeat_ttl

    def heartbeat(self, body):
        worker_id = _text(body, "worker_id", identifier=True)
        projects = _identifiers(body, "projects")
        slots = _integer(_required(body, "slots"), "slots")
        running = _identifiers(body, "running_run_ids")
        self._check_worker_projects(worker_id, projects)
        with self._transaction(write=True) as conn:
            conn.execute("""
                INSERT INTO worker_heartbeats(worker_id, last_seen, reported_projects, slots, reported_running_run_ids)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET last_seen = excluded.last_seen,
                    reported_projects = excluded.reported_projects, slots = excluded.slots,
                    reported_running_run_ids = excluded.reported_running_run_ids
            """, (worker_id, self._clock(), _dumps(projects), slots, _dumps(running)))
        return {}

    def workers(self, body):
        with self._transaction() as conn:
            heartbeats = {row["worker_id"]: row for row in conn.execute("SELECT * FROM worker_heartbeats")}
            agent_claims = {row["worker_id"]: dict(row) for row in conn.execute("""
                SELECT worker_id, task_id, claim_id, claimed_at FROM agent_claims WHERE released_at IS NULL
            """)}
            runs = defaultdict(list)
            now = self._clock()
            for row in conn.execute("""
                SELECT worker_id, run_id, task_id, project_id, claimed_at
                FROM runs WHERE status = 'running' ORDER BY seq
            """):
                started = row["claimed_at"]
                runs[row["worker_id"]].append({
                    "run_id": row["run_id"], "task_id": row["task_id"], "project_id": row["project_id"],
                    "elapsed_seconds": None if started is None else max(0.0, now - started),
                })
            configured = self._configured_workers
            worker_ids = heartbeats.keys() | runs.keys() if configured is None else configured
            result = []
            for worker_id in sorted(worker_ids):
                heartbeat = heartbeats.get(worker_id)
                active = runs.get(worker_id, [])
                last_seen = None if heartbeat is None else heartbeat["last_seen"]
                online = self._online(now, last_seen)
                result.append({
                    "worker_id": worker_id, "online": online,
                    "status": ("busy" if active or worker_id in agent_claims else "idle") if online else "offline",
                    "last_seen": last_seen, "projects": [] if configured is None else list(configured[worker_id]),
                    "slots": 0 if heartbeat is None else heartbeat["slots"],
                    "reported_projects": [] if heartbeat is None else _loads(heartbeat["reported_projects"]),
                    "reported_running_run_ids": [] if heartbeat is None else _loads(heartbeat["reported_running_run_ids"]),
                    "active_runs": active,
                    "active_agent_claim": agent_claims.get(worker_id),
                })
            return result

    def claim(self, body):
        worker_id = _text(body, "worker_id", identifier=True)
        projects = tuple(dict.fromkeys(_identifiers(body, "projects")))
        self._check_worker_projects(worker_id, projects)
        target = _dumps(worker_id)
        with self._transaction(write=True) as conn:
            now = self._clock()
            if self._configured_workers is not None:
                heartbeat = conn.execute("SELECT last_seen FROM worker_heartbeats WHERE worker_id = ?",
                                         (worker_id,)).fetchone()
                if heartbeat is None or not self._online(now, heartbeat["last_seen"]):
                    raise APIError(409, "worker must send a fresh heartbeat before claiming")
            run = None
            # Respect SQLite's host parameter limit, including on older builds.
            for offset in range(0, len(projects), 900):
                batch = projects[offset:offset + 900]
                placeholders = ",".join("?" for _ in batch)
                candidate = conn.execute(f"""
                    SELECT seq, run_id, task_id, project_id, spec, version FROM runs
                    WHERE project_id IN ({placeholders}) AND status = 'queued'
                      AND (target_worker IS NULL OR target_worker = ?)
                    ORDER BY seq LIMIT 1
                """, (*batch, target)).fetchone()
                if candidate is not None and (run is None or candidate["seq"] < run["seq"]):
                    run = candidate
            if run is None:
                return None
            conn.execute("UPDATE runs SET status = 'running', worker_id = ?, claimed_at = ? WHERE seq = ?",
                         (worker_id, now, run["seq"]))
            return {
                "run_id": run["run_id"], "task_id": run["task_id"], "project_id": run["project_id"],
                "spec": _loads(run["spec"]), "version": run["version"],
            }

    def finish(self, body):
        worker_id = _text(body, "worker_id", identifier=True)
        run_id = _text(body, "run_id", identifier=True)
        result = _required(body, "result")
        self._check_worker_projects(worker_id)
        with self._transaction(write=True) as conn:
            run = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if run is None:
                raise APIError(404, "run not found")
            self._check_worker_projects(worker_id, (run["project_id"],))
            if run["worker_id"] != worker_id:
                raise APIError(409, "run is not claimed by this worker")
            if run["status"] == "finished":
                return {}
            record = _run_record(run)
            expectation = _expectation(record["spec"], result)
            conn.execute("UPDATE runs SET status = 'finished', result = ?, expectation = ? WHERE run_id = ?",
                         (_dumps(result), expectation, run_id))
            event = {**record, "status": "finished", "result": result, "expectation": expectation}
            conn.execute("INSERT INTO events(task_id, type, content) VALUES (?, ?, ?)",
                         (run["task_id"], "run.finished", _dumps(event)))
        return {}

    def runs(self, body, *, agent=False):
        task_id = _text(body, "task_id", identifier=True)
        with self._transaction() as conn:
            if agent:
                self._agent_claim(conn, body, task_id)
            self._task(conn, task_id)
            return [_run_record(row) for row in conn.execute(
                "SELECT * FROM runs WHERE task_id = ? ORDER BY seq", (task_id,))]


class _Handler(BaseHTTPRequestHandler):
    timeout = 30

    def _respond(self, status, result):
        data = _dumps(result).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_error(self, code, message=None, explain=None):
        self._respond(code, {"error": message or HTTPStatus(code).phrase})

    def do_POST(self):
        try:
            values = self.headers.get_all("Authorization", [])
            scheme, _, token = values[0].partition(" ") if len(values) == 1 else ("", "", "")
            operation = self.path[1:]
            if scheme.lower() != "bearer":
                raise APIError(401, "invalid bearer token")
            credential = token.encode("latin-1")
            worker_id = None
            if self.server.worker_tokens is not None and operation in _WORKER_OPERATIONS:
                worker_id = self.server.worker_tokens.get(sha256(credential).digest())
                if worker_id is None:
                    raise APIError(401, "invalid bearer token")
            elif not hmac.compare_digest(credential, self.server.token):
                raise APIError(401, "invalid bearer token")
            if operation not in _OPERATIONS:
                raise APIError(404, "unknown operation")
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal() \
                    or self.headers.get("Transfer-Encoding") is not None:
                raise APIError(400, "expected one Content-Length and no Transfer-Encoding")
            if len(lengths[0].lstrip("0")) > len(str(_MAX_BODY)):
                raise APIError(413, "request body too large")
            length = int(lengths[0].lstrip("0") or "0")
            if length > _MAX_BODY:
                raise APIError(413, "request body too large")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise APIError(400, "incomplete request body")
            try:
                body = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
                if worker_id is not None and isinstance(body, dict):
                    if _text(body, "worker_id", identifier=True) != worker_id:
                        raise APIError(403, "bearer token does not belong to worker_id")
                result = self.server.coordinator.dispatch(operation, body)
            except (ValueError, RecursionError) as exc:
                raise APIError(400, "invalid JSON or value outside the supported range") from exc
        except APIError as exc:
            self.send_error(exc.status, str(exc))
        except TimeoutError:
            self.send_error(408, "request body timed out")
        except sqlite3.Error:
            logging.exception("coordinator database error")
            self.send_error(500, "database error")
        else:
            self._respond(200, result)


def _bearer_token(token, name):
    if not isinstance(token, str) or not token or any(not 33 <= ord(c) <= 126 for c in token):
        raise ValueError(f"{name} must be a nonempty printable ASCII token without spaces")
    return token.encode("ascii")


class CoordinatorServer(ThreadingHTTPServer):
    def __init__(self, address, coordinator, token, worker_tokens=None):
        self.token = _bearer_token(token, "KOEROS_TOKEN")
        self.worker_tokens = None
        if worker_tokens is not None:
            if not isinstance(worker_tokens, Mapping):
                raise ValueError("worker_tokens must be a mapping of worker IDs to bearer tokens")
            self.worker_tokens = {}
            for worker_id, worker_token in worker_tokens.items():
                try:
                    _text({"worker_id": worker_id}, "worker_id", identifier=True)
                except APIError as exc:
                    raise ValueError(str(exc)) from exc
                encoded = _bearer_token(worker_token, "worker token")
                digest = sha256(encoded).digest()
                if hmac.compare_digest(encoded, self.token) or digest in self.worker_tokens:
                    raise ValueError("worker tokens must be unique and distinct from the coordinator token")
                self.worker_tokens[digest] = worker_id
        self.coordinator = coordinator
        super().__init__(address, _Handler)


