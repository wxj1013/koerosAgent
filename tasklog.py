"""Append-only task logs under a project directory, and the Task projection folded from them.

The orchestrator is the only writer. Layout, fixed for the life of a process:

    <project>/log/core/<task_id>.jsonl
    <project>/log/conversation/<task_id>.jsonl
    <project>/log/execution/<task_id>.jsonl

Switching the project directory is a configuration change and requires a restart.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


LOG_KINDS = ("core", "conversation", "execution")
_LOCK = Lock()
_HIDDEN = {"_jobs", "_events"}


def log_file(project, kind, task_id):
    if kind not in LOG_KINDS:
        raise ValueError(f"unknown log kind: {kind}")
    return Path(project) / "log" / kind / f"{task_id}.jsonl"


def read_records(path):
    """Return complete records. A torn final line is ignored. Duplicate seq keeps the first."""
    if not path.exists():
        return []
    seen = set()
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        seq = record.get("seq")
        if type(seq) is not int or seq in seen:
            continue
        seen.add(seq)
        records.append(record)
    records.sort(key=lambda item: item["seq"])
    return records


def max_seq(project, task_id):
    highest = 0
    for kind in LOG_KINDS:
        for record in read_records(log_file(project, kind, task_id)):
            highest = max(highest, record["seq"])
    return highest


def append_record(project, kind, task_id, event, fields, seq):
    """Append one record. Caller supplies a task-wide seq and holds the transaction."""
    if type(seq) is not int or seq < 1:
        raise ValueError("log seq must be a positive integer")
    path = log_file(project, kind, task_id)
    payload = dict(fields)
    for reserved in ("seq", "time", "task_id", "event"):
        payload.pop(reserved, None)
    record = {
        "seq": seq,
        "time": datetime.now(timezone.utc).isoformat(),
        "task_id": task_id,
        "event": event,
        **payload,
    }
    line = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
    return record


def blank_projection(version=1, criteria=None):
    return {
        "version": version,
        "criteria": criteria,
        "skill": None,
        "skill_id": None,
        "skill_inputs": {},
        "skill_runs": [],
        "skill_fathers": [],
        "deliveries": [],
        "waiting": [],
        "waiting_batch": None,
        "open_turn": None,
        "final": None,
        "consumed_batches": [],
        "_jobs": {},
    }


def _frame(state):
    return {
        "skill": state.get("skill"),
        "skill_id": state.get("skill_id"),
        "skill_runs": list(state.get("skill_runs") or []),
        "skill_inputs": dict(state.get("skill_inputs") or {}),
    }


def fold_one(state, record):
    """Apply one execution record. Repeated job ids and batch consumption are ignored."""
    state.setdefault("skill_fathers", [])
    state.setdefault("deliveries", [])
    state.setdefault("waiting", [])
    state.setdefault("skill_runs", [])
    state.setdefault("skill_inputs", {})
    state.setdefault("consumed_batches", [])
    state.setdefault("_jobs", {})
    event = record.get("event")
    if event == "user.updated":
        state["version"] = record["version"]
        if "criteria" in record:
            state["criteria"] = record["criteria"]
        state["final"] = None
    elif event == "skill.activated":
        if record.get("action") == "call":
            state["skill_fathers"].append(_frame(state))
        state["skill"] = record["skill"]
        state["skill_id"] = record["skill_id"]
        state["skill_inputs"] = dict(record.get("inputs") or {})
        state["skill_runs"] = []
    elif event in ("skill.finished", "skill.rejected"):
        if event == "skill.finished":
            state["deliveries"].append({
                "skill": record["skill"],
                "status": "accepted",
                "evidence": record.get("evidence"),
                "version": record.get("version"),
                "skill_id": record.get("skill_id"),
            })
        fathers = state["skill_fathers"]
        if fathers:
            state.update(fathers.pop())
        else:
            state.update(skill=None, skill_id=None, skill_runs=[], skill_inputs={})
    elif event == "job.submitted":
        if record["job_id"] in state["_jobs"]:
            return state
        ref = record.get("run_id") or record["job_id"]
        state["waiting"].append(ref)
        state["waiting_batch"] = record["batch_id"]
        if record.get("run_id") and record.get("skill_id") and record.get("skill_id") == state.get("skill_id"):
            state["skill_runs"].append(record["run_id"])
        state["_jobs"][record["job_id"]] = {
            "job_id": record["job_id"],
            "batch_id": record["batch_id"],
            "kind": record.get("kind"),
            "run_id": record.get("run_id"),
            "turn_id": record.get("turn_id"),
            "finished": False,
            "result": None,
        }
    elif event == "job.finished":
        job = state["_jobs"].get(record["job_id"])
        if job is not None and not job["finished"]:
            job["finished"] = True
            job["result"] = record.get("result")
            job["queue_seconds"] = record.get("queue_seconds")
            job["exec_seconds"] = record.get("exec_seconds")
    elif event == "batch.consumed":
        batch_id = record["batch_id"]
        if batch_id not in state["consumed_batches"]:
            state["consumed_batches"].append(batch_id)
        if state.get("waiting_batch") == batch_id:
            state["waiting"] = []
            state["waiting_batch"] = None
    elif event == "llm.turn":
        calls = list(record.get("tool_calls") or [])
        if not calls:
            return state
        state["open_turn"] = {
            "turn_id": record["turn_id"],
            "next": 0,
            "allowed": list(record.get("allowed") or []),
            "tool_calls": calls,
            "claim_id": record.get("claim_id"),
        }
    elif event == "tool.result":
        turn = state.get("open_turn")
        if turn and turn["turn_id"] == record.get("turn_id") and record.get("index") == turn["next"]:
            turn["next"] = record["index"] + 1
            if turn["next"] >= len(turn["tool_calls"]):
                state["open_turn"] = None
    elif event == "task.reported":
        state["final"] = {
            "objective": record.get("objective"),
            "status": record.get("status"),
            "conclusion": record.get("conclusion"),
            "next_step": record.get("next_step"),
            "artifacts": list(record.get("artifacts") or []),
            "version": record.get("version"),
        }
    return state


def fold(records, *, version=1, criteria=None):
    state = blank_projection(version, criteria)
    for record in records:
        fold_one(state, record)
    return state


def pending_batch(state, execution):
    """The settled-but-unconsumed async batch, including failed attempts from its turn."""
    batch_id = state.get("waiting_batch")
    if not batch_id or batch_id in state["consumed_batches"]:
        return None
    jobs = [dict(job) for job in state["_jobs"].values() if job["batch_id"] == batch_id]
    if not jobs or not all(job["finished"] for job in jobs):
        return None
    turn_ids = {job.get("turn_id") for job in jobs if job.get("turn_id")}
    errors = [
        record for record in execution
        if record.get("event") == "tool.result" and not record.get("ok") and record.get("turn_id") in turn_ids
    ]
    return {"batch_id": batch_id, "jobs": jobs, "errors": errors}


def projection_view(state):
    return {key: value for key, value in state.items() if key not in _HIDDEN and key != "consumed_batches"}


def transcript_for(execution, claim_id):
    """Tool thread for this claim, plus the assistant turn it resumes."""
    current = [
        record for record in execution
        if record.get("claim_id") == claim_id and (
            record.get("event") == "tool.result"
            or (record.get("event") == "llm.turn" and record.get("tool_calls"))
        )
    ]
    turn_ids = {record["turn_id"] for record in current if record.get("event") == "tool.result" and record.get("turn_id")}
    prior = [
        record for record in execution
        if record.get("event") == "llm.turn" and record.get("turn_id") in turn_ids and record not in current
    ]
    merged = prior + current
    merged.sort(key=lambda record: record["seq"])
    return merged
