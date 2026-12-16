import json
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Thread
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coordinator import Coordinator, CoordinatorServer


class CoordinatorTest(unittest.TestCase):
    token = "coordinator-test-token"

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "queue.sqlite3"
        self.server = None
        self.start_server()
        self.addCleanup(self.stop_server)

    def start_server(self, worker_tokens=None, **coordinator_options):
        self.server = CoordinatorServer(("127.0.0.1", 0), Coordinator(self.db, **coordinator_options),
                                        self.token, worker_tokens=worker_tokens)
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        self.thread.start()

    def restart_server(self, **options):
        self.stop_server()
        self.start_server(**options)

    def stop_server(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join()
            self.server = None

    def post(self, path, body, auth):
        conn = HTTPConnection(*self.server.server_address, timeout=10)
        headers = {"Content-Type": "application/json"}
        if auth is not None:
            headers["Authorization"] = auth
        try:
            conn.request("POST", path, body, headers)
            response = conn.getresponse()
            self.assertEqual(response.headers.get_content_type(), "application/json")
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def call(self, operation, expected_status=200, *, token=None, **body):
        auth = f"Bearer {self.token if token is None else token}"
        status, result = self.post(f"/{operation}", json.dumps(body), auth)
        self.assertEqual(status, expected_status, result)
        return result

    def heartbeat(self, worker_id="w", *, projects=None, slots=2, running_run_ids=None, **options):
        return self.call("heartbeat", worker_id=worker_id, projects=["p"] if projects is None else projects,
                         slots=slots, running_run_ids=[] if running_run_ids is None else running_run_ids, **options)

    def create(self, project_id="p"):
        return self.call("create", project_id=project_id, content="initial")["task_id"]

    def submit(self, task_id, run_id, spec, project_id="p", version=1):
        return self.call("submit", task_id=task_id, run_id=run_id, project_id=project_id,
                         spec=spec, version=version)

    def test_http_authentication_and_bad_requests(self):
        for auth in (None, "Basic abc", "Bearer wrong"):
            status, error = self.post("/tasks", "{}", auth)
            self.assertEqual(status, 401)
            self.assertIn("error", error)
        for bad_body in ("[]", "{", '{"bad": NaN}'):
            status, error = self.post("/tasks", bad_body, f"Bearer {self.token}")
            self.assertEqual(status, 400)
            self.assertIn("error", error)
        self.call("unknown", 404)
        self.call("create", 400, content="missing project")
        self.assertEqual(self.call("tasks"), [])

    def test_checkpoint_consumes_only_selected_events_and_checks_revision(self):
        task_id = self.create()
        initial = self.call("load", task_id=task_id)
        self.assertEqual(initial, {
            "task_id": task_id, "project_id": "p", "content": "initial", "history": [], "state": {},
            "version": 1, "status": "ready", "events": [], "reports": [], "revision": 0,
            "initial_content": "initial", "initial_criteria": None, "criteria": None,
        })
        self.assertEqual(self.call("tasks"), [task_id])
        self.assertEqual(self.call("update", task_id=task_id, content="first"), {})
        first = self.call("load", task_id=task_id)
        first_event, = first["events"]
        self.assertEqual(first_event, {"id": first_event["id"], "type": "user.updated",
                                       "content": "first", "version": 2})
        self.assertEqual(first["revision"], initial["revision"])

        self.call("update", task_id=task_id, content="second")
        history = [{"role": "user", "content": "first"}, {"meta": [True, None, 1.5]}]
        state = {"active_runs": ["r"]}
        self.assertEqual(self.call("save", task_id=task_id, history=history, state=state,
                                   event_ids=[first_event["id"]], revision=first["revision"], status="done"), {})
        second = self.call("load", task_id=task_id)
        second_event, = second["events"]
        self.assertEqual(second_event["content"], "second")
        self.assertEqual(second_event["version"], 3)
        self.assertEqual(second["version"], 3)
        self.assertEqual(second["content"], "second")
        self.assertEqual(second["initial_content"], "initial")
        self.assertEqual(second["revision"], first["revision"] + 1)
        self.assertEqual(second["status"], "done")
        self.assertEqual(second["history"], history)
        self.assertEqual(second["state"], state)
        self.assertEqual(self.call("tasks"), [task_id])

        self.call("save", 409, task_id=task_id, history=[], state={}, event_ids=[second_event["id"]],
                  revision=first["revision"], status="waiting")
        self.assertEqual(self.call("load", task_id=task_id), second)
        self.call("save", task_id=task_id, history=history, event_ids=[second_event["id"]],
                  revision=second["revision"], status="waiting")
        self.assertEqual(self.call("tasks"), [])
        self.assertEqual(self.call("load", task_id=task_id)["state"], state)

    def test_duplicate_submit_and_finish_across_restart(self):
        task_id = self.create()
        self.call("save", task_id=task_id, history=["checkpoint"], state={"x": 5}, event_ids=[],
                  revision=0, status="waiting")
        spec = {"target_worker": "worker-1", "payload": ["example", None]}
        self.call("submit", 409, task_id=task_id, run_id="r", project_id="wrong", spec=spec, version=1)
        self.assertEqual(self.submit(task_id, "r", spec), {"run_id": "r"})
        self.assertEqual(self.submit(task_id, "r", "ignored", version=2), {"run_id": "r"})
        self.assertEqual(self.call("tasks"), [])
        unrelated = self.create(project_id="other")
        self.call("submit", 409, task_id=unrelated, run_id="r", project_id="other", spec=None, version=1)
        self.call("save", task_id=unrelated, history=[], event_ids=[], revision=0, status="done")
        self.assertIsNone(self.call("claim", worker_id="worker-1", projects=["wrong"]))
        self.assertIsNone(self.call("claim", worker_id="worker-2", projects=["p"]))
        self.assertEqual(self.call("claim", worker_id="worker-1", projects=["p"]),
                         {"run_id": "r", "task_id": task_id, "project_id": "p", "spec": spec, "version": 1})

        self.stop_server()
        self.start_server()
        self.assertEqual(self.call("load", task_id=task_id)["history"], ["checkpoint"])
        self.assertEqual(self.call("load", task_id=task_id)["state"], {"x": 5})
        self.assertIsNone(self.call("claim", worker_id="worker-1", projects=["p"]))
        running, = self.call("runs", task_id=task_id)
        self.assertEqual(running["status"], "running")
        self.assertIsNone(running["result"])
        self.call("finish", 409, worker_id="worker-2", run_id="r", result="unauthorized")
        self.assertEqual(self.call("load", task_id=task_id)["events"], [])
        self.assertEqual(self.call("finish", worker_id="worker-1", run_id="r", result=["ok"]), {})

        self.stop_server()
        self.start_server()
        self.assertEqual(self.call("finish", worker_id="worker-1", run_id="r", result="ignored"), {})
        self.assertEqual(self.submit(task_id, "r", {}), {"run_id": "r"})
        snapshot = self.call("load", task_id=task_id)
        finished, = snapshot["events"]
        run, = self.call("runs", task_id=task_id)
        self.assertEqual(snapshot["revision"], 1)
        self.assertEqual(finished["type"], "run.finished")
        self.assertEqual(finished["content"], run)
        self.assertEqual(run, {"run_id": "r", "task_id": task_id, "project_id": "p", "status": "finished",
                               "spec": spec, "version": 1, "result": ["ok"], "worker_id": "worker-1",
                               "expectation": "unknown"})
        self.assertEqual(self.call("tasks"), [task_id])
        self.call("save", task_id=task_id, history=[], event_ids=[finished["id"]], revision=1, status="done")
        self.call("finish", worker_id="worker-1", run_id="r", result="still ignored")
        self.assertEqual(self.call("tasks"), [])
        self.assertEqual(self.call("load", task_id=task_id)["events"], [])
        self.assertEqual(self.call("runs", task_id=task_id), [run])
        self.call("update", task_id=task_id, content="continue after done")
        self.assertEqual(self.call("tasks"), [task_id])

    def test_criteria_snapshot_and_run_expectation(self):
        original = {"metric": "score", "threshold": 0.8, "comparison": "gte"}
        replacement = {"metric": "loss", "threshold": 0.1, "comparison": "lte"}
        task_id = self.call("create", project_id="p", content="original", criteria=original)["task_id"]
        self.call("update", task_id=task_id, content="changed", criteria=replacement)
        self.call("update", task_id=task_id, content="still here")
        self.assertEqual(self.call("load", task_id=task_id)["criteria"], replacement)
        self.call("update", task_id=task_id, content="clear", criteria=None)
        self.call("update", 400, task_id=task_id, content="bad", criteria={**replacement, "threshold": True})
        task = self.call("load", task_id=task_id)
        self.assertEqual(task["initial_criteria"], original)
        self.assertIsNone(task["criteria"])
        self.assertEqual(task["events"][0]["criteria"], replacement)
        self.assertNotIn("criteria", task["events"][1])
        self.assertIn("criteria", task["events"][2])
        self.assertIsNone(task["events"][2]["criteria"])
        self.assertEqual(task["version"], 4)

        for run_id, criteria, metrics, verdict in (
            ("equal", original, {"score": 0.8}, "met"),
            ("fails", replacement, {"loss": 0.2}, "not_met"),
            ("missing", original, {"no score": 1}, "unknown"),
            ("boolean", original, {"score": True}, "unknown"),
        ):
            self.submit(task_id, run_id, {"criteria": criteria})
            self.assertEqual(self.call("claim", worker_id="w", projects=["p"])["run_id"], run_id)
            self.call("finish", worker_id="w", run_id=run_id, result={"metrics": metrics})
            self.assertEqual(self.call("runs", task_id=task_id)[-1]["expectation"], verdict)
            self.assertEqual(self.call("load", task_id=task_id)["events"][-1]["content"]["expectation"], verdict)

    def test_worker_monitoring_uses_persisted_coordinator_timestamps_and_claims(self):
        now = [1_000.0]
        options = {"workers": {"w": ["p", "q"], "backup": ["p"]}, "clock": lambda: now[0], "heartbeat_ttl": 5}
        self.restart_server(**options)
        absent = {"worker_id": "w", "online": False, "status": "offline", "last_seen": None,
                  "projects": ["p", "q"], "slots": 0, "reported_projects": [],
                  "reported_running_run_ids": [], "active_runs": [], "active_agent_claim": None}
        self.assertEqual(self.call("workers"), [{**absent, "worker_id": "backup", "projects": ["p"]}, absent])
        task = self.create()
        self.submit(task, "r", {})
        self.call("claim", 409, worker_id="w", projects=["p"])

        self.assertEqual(self.heartbeat(running_run_ids=["not-a-claim"]), {})
        idle = {**absent, "online": True, "status": "idle", "last_seen": 1_000.0,
                "slots": 2, "reported_projects": ["p"], "reported_running_run_ids": ["not-a-claim"]}
        self.assertEqual(self.call("workers")[1], idle)
        now[0] = 1_001.0
        self.assertEqual(self.call("claim", worker_id="w", projects=["p"])["run_id"], "r")
        now[0] = 1_002.0
        self.heartbeat(slots=3, running_run_ids=[])
        now[0] = 1_003.5
        self.restart_server(**options)
        active = {"run_id": "r", "task_id": task, "project_id": "p", "elapsed_seconds": 2.5}
        busy = {**idle, "status": "busy", "last_seen": 1_002.0, "slots": 3,
                "reported_running_run_ids": [], "active_runs": [active]}
        self.assertEqual(self.call("workers")[1], busy)

        now[0] = 1_007.0  # Exactly at the TTL, the worker is offline.
        offline = {**busy, "online": False, "status": "offline", "active_runs": [{**active, "elapsed_seconds": 6.0}]}
        self.assertEqual(self.call("workers")[1], offline)
        self.call("claim", 409, worker_id="w", projects=["p"])
        self.heartbeat("backup")
        self.assertIsNone(self.call("claim", worker_id="backup", projects=["p"]))
        self.assertEqual(self.call("finish", worker_id="w", run_id="r", result=None), {})
        self.heartbeat(running_run_ids=["r"])  # A late report does not resurrect a finished run.
        self.assertEqual(self.call("workers")[1], {**idle, "last_seen": 1_007.0, "reported_running_run_ids": ["r"]})

    def test_allowlist_rejects_unregistered_workers_and_cross_project_requests(self):
        self.restart_server(workers={"w": ["p"], "q-worker": ["q"], "other-p-worker": ["p"]})
        task = self.create("q")
        self.submit(task, "q-run", {}, project_id="q")
        self.heartbeat("unknown", expected_status=403)
        self.call("claim", 403, worker_id="unknown", projects=[])
        self.call("finish", 403, worker_id="unknown", run_id="q-run", result=None)
        self.heartbeat("w")
        self.heartbeat("w", projects=["p", "q"], slots=99, expected_status=403)
        self.assertEqual({w["worker_id"]: w["slots"] for w in self.call("workers")},
                         {"w": 2, "q-worker": 0, "other-p-worker": 0})
        self.call("claim", 403, worker_id="w", projects=["p", "q"])
        self.assertIsNone(self.call("claim", worker_id="w", projects=["p"]))
        self.heartbeat("q-worker", projects=["q"])
        self.assertEqual(self.call("claim", worker_id="q-worker", projects=["q"])["run_id"], "q-run")
        self.call("finish", 403, worker_id="w", run_id="q-run", result=None)
        self.restart_server(workers={"q-worker": ["p"]})
        self.call("finish", 403, worker_id="q-worker", run_id="q-run", result=None)
        self.restart_server(workers={})
        self.assertEqual(self.call("workers"), [])
        self.heartbeat("w", expected_status=403)

    def test_worker_http_tokens_are_bound_to_worker_and_operation(self):
        self.restart_server(workers={"w": ["p"], "other": ["p"]},
                            worker_tokens={"w": "w-token", "other": "other-token"})
        task = self.create()
        self.submit(task, "r", {})
        self.heartbeat(expected_status=401)
        self.heartbeat(token="incorrect", expected_status=401)
        self.heartbeat(token="other-token", expected_status=403)
        self.call("claim", 401, worker_id="w", projects=["p"])
        self.call("claim", 403, token="other-token", worker_id="w", projects=["p"])
        self.call("workers", 401, token="w-token")
        self.call("tasks", 401, token="w-token")
        self.assertEqual(self.heartbeat(token="w-token"), {})
        self.assertEqual(self.call("claim", token="w-token", worker_id="w", projects=["p"])["run_id"], "r")
        self.call("finish", 401, worker_id="w", run_id="r", result=None)
        self.call("finish", 403, token="other-token", worker_id="w", run_id="r", result=None)
        self.call("finish", 409, token="other-token", worker_id="other", run_id="r", result=None)
        self.assertEqual(self.call("finish", token="w-token", worker_id="w", run_id="r", result=None), {})

    def test_heartbeat_validates_reported_fields(self):
        for bad in ({"projects": "p"}, {"projects": [""]}, {"projects": ["\ud800"]},
                    {"running_run_ids": [1]}, {"slots": -1}, {"slots": True}):
            with self.subTest(bad=bad):
                self.heartbeat(expected_status=400, **bad)
        self.call("heartbeat", 400, worker_id="w", projects=["p"], slots=0)
        self.assertEqual(self.call("workers"), [])
        self.assertEqual(self.heartbeat(slots=0), {})
        self.assertEqual(self.call("workers")[0]["projects"], [])

    def test_migrates_existing_runs_without_inventing_elapsed_time(self):
        task = self.create()
        self.submit(task, "legacy", {})
        self.call("claim", worker_id="w", projects=["p"])
        self.stop_server()
        conn = sqlite3.connect(self.db)
        try:
            conn.execute("ALTER TABLE runs DROP COLUMN claimed_at")
            conn.commit()
        finally:
            conn.close()
        self.start_server(workers={"w": ["p"]})
        worker, = self.call("workers")
        self.assertEqual(worker["active_runs"], [{"run_id": "legacy", "task_id": task, "project_id": "p",
                                                   "elapsed_seconds": None}])
        self.assertEqual(self.call("finish", worker_id="w", run_id="legacy", result=None), {})

    def test_competing_workers_only_claim_once(self):
        task_id = self.create()
        self.submit(task_id, "r", [1, {"arbitrary": True}, None])
        contestants = 6
        ready = Barrier(contestants, timeout=5)

        def claim(number):
            ready.wait()
            return number, self.call("claim", worker_id=f"worker-{number}", projects=["p"])

        with ThreadPoolExecutor(max_workers=contestants) as pool:
            results = list(pool.map(claim, range(contestants)))
        (winner, run), = [(worker, run) for worker, run in results if run is not None]
        self.assertEqual(run["run_id"], "r")
        self.assertEqual(run["spec"], [1, {"arbitrary": True}, None])
        self.assertEqual(self.call("runs", task_id=task_id)[0]["worker_id"], f"worker-{winner}")
        self.assertEqual(self.call("finish", worker_id=f"worker-{winner}", run_id="r", result=None), {})


if __name__ == "__main__":
    unittest.main()
