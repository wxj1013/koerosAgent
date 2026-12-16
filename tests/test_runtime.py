import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coordinator import Coordinator, CoordinatorServer
from coordinator_client import CoordinatorClient
from main import start
from runtime_config import RuntimeConfig
from worker import Worker


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.project = self.root / "project"
        self.project.mkdir()

    def profile(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return RuntimeConfig(path)

    def test_config_selects_role_and_resolves_paths_relative_to_config(self):
        with patch.dict(os.environ, {"CENTRAL_KEY": "admin", "NODE_KEY": "node-secret"}):
            central = self.profile("central.json", {"mode": "orchestrator", "database": "db/koeros.db",
                "token_env": "CENTRAL_KEY", "workers": {"node-a": {"projects": ["chess"], "token_env": "NODE_KEY"}}})
            worker = self.profile("worker.json", {"mode": "worker", "url": "http://127.0.0.1:7778",
                "token_env": "NODE_KEY", "worker_id": "node-a", "projects": {"chess": "project"}})
            options = central.orchestrator_settings()
            self.assertEqual(options["worker_tokens"], {"node-a": "node-secret"})
            self.assertEqual(options["db"], self.root / "db" / "koeros.db")
            self.assertEqual(worker.worker_settings()["projects"], {"chess": self.project})
            self.assertEqual(worker.worker_settings()["secret_env"], ("NODE_KEY",))
            with patch.dict(os.environ, {"NODE_KEY": "admin"}):
                with self.assertRaisesRegex(ValueError, "必须不同"):
                    central.orchestrator_settings()

    def test_unified_launcher_routes_both_modes(self):
        with patch.dict(os.environ, {"CENTRAL_KEY": "admin", "NODE_KEY": "node-secret"}):
            central = self.profile("central.json", {"mode": "orchestrator", "database": "db/koeros.db",
                "token_env": "CENTRAL_KEY", "workers": {"node-a": {"projects": ["chess"], "token_env": "NODE_KEY"}}})
            worker = self.profile("worker.json", {"mode": "worker", "url": "http://127.0.0.1:7778",
                "token_env": "NODE_KEY", "worker_id": "node-a", "projects": {"chess": "project"}})
            with patch("coordinator.CoordinatorServer") as server:
                start(central)
                self.assertEqual(server.call_args.kwargs["worker_tokens"], {"node-a": "node-secret"})
                server.return_value.__enter__.return_value.serve_forever.assert_called_once()
            with patch("worker.Worker") as node:
                start(worker)
                self.assertEqual(node.call_args.kwargs["worker_id"], "node-a")
                node.return_value.serve.assert_called_once()

    def test_worker_heartbeats_while_real_process_is_running(self):
        code = '''import os, time
from pathlib import Path
assert 'NODE_KEY' not in os.environ
root = Path(os.environ['KOEROS_PROJECT_DIR'])
while not (root / 'release').exists():
    time.sleep(0.05)
print('done')
'''
        (self.project / "train.py").write_text(code, encoding="utf-8")
        central = Coordinator(self.root / "db.sqlite3", workers={"node-a": ["chess"], "node-b": ["chess"]}, heartbeat_ttl=0.8)
        with CoordinatorServer(("127.0.0.1", 0), central, "admin", worker_tokens={"node-a": "node-secret"}) as server:
            http = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            http.start()
            url = f"http://127.0.0.1:{server.server_port}"
            admin = CoordinatorClient(url, "admin", timeout=2)
            node = Worker(CoordinatorClient(url, "node-secret", timeout=2), "node-a", {"chess": self.project},
                          state_dir=self.root / "state", poll_interval=0.04, heartbeat_interval=0.05, secret_env=("NODE_KEY",))
            stop = Event()
            worker = Thread(target=node.serve, kwargs={"stop": stop}, daemon=True)

            def observe(predicate):
                end = time.monotonic() + 10
                while time.monotonic() < end:
                    a, b = admin.call("workers")
                    self.assertEqual((b["worker_id"], b["status"], b["last_seen"]), ("node-b", "offline", None))
                    if predicate(a):
                        return a
                    time.sleep(0.04)
                self.fail(f"Worker status did not reach expected state: {a}")

            try:
                with patch.dict(os.environ, {"NODE_KEY": "not-for-child"}):
                    worker.start()
                    observe(lambda a: a["status"] == "idle")
                    task = admin.call("create", project_id="chess", content="test")
                    admin.call("submit", task_id=task["task_id"], project_id="chess", run_id="demo", version=1,
                               spec={"script_path": "train.py", "timeout": 8})
                    first = observe(lambda a: a["status"] == "busy" and a["reported_running_run_ids"] == ["demo"])
                    later = observe(lambda a: a["status"] == "busy" and a["last_seen"] > first["last_seen"])
                    self.assertEqual(later["active_runs"][0]["run_id"], "demo")
                    self.assertGreater(later["active_runs"][0]["elapsed_seconds"], 0)
                    (self.project / "release").touch()
                    observe(lambda a: a["status"] == "idle")
                    self.assertEqual(admin.call("runs", **task)[0]["result"]["status"], "succeeded")
                    stop.set()
                    worker.join(timeout=3)
                    self.assertFalse(worker.is_alive())
                    observe(lambda a: a["status"] == "offline")
            finally:
                (self.project / "release").touch()
                stop.set()
                if worker.ident is not None:
                    worker.join(timeout=10)
                server.shutdown()
                http.join()


if __name__ == "__main__":
    unittest.main()
