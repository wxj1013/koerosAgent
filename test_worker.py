"""Worker contract tests with real Python child processes and a local HTTP double."""

from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import tempfile
import textwrap
from threading import Thread
import unittest
from unittest.mock import patch

if __package__:
    from .coordinator_client import CoordinatorClient, CoordinatorHTTPError, CoordinatorTransportError
    from .worker import Worker
else:
    from coordinator_client import CoordinatorClient, CoordinatorHTTPError, CoordinatorTransportError
    from worker import Worker


@contextmanager
def coordinator(respond):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            response = respond(self.path, self.headers["Authorization"], payload)
            if response is None:  # Simulate a lost acknowledgement after applying the request.
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            code, value, *overstated_length = response
            body = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(overstated_length[0] if overstated_length else len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield CoordinatorClient(f"http://127.0.0.1:{server.server_port}", "test-token", timeout=2)
        finally:
            server.shutdown()
            thread.join()


class WorkerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name).resolve()
        self.project = self.base / "local project"
        self.project.mkdir()
        self.state = self.base / "state"
        self.client = CoordinatorClient("http://127.0.0.1:1", "test-token")

    def worker(self, client=None):
        return Worker(client or self.client, "worker-A", {"ml": self.project},
                      state_dir=self.state, device="7", poll_interval=0.02)

    def script(self, source):
        path = self.project / "train.py"
        path.write_text(textwrap.dedent(source), encoding="utf-8")
        return path

    def lease(self, run_id="run-1", **spec):
        return {"run_id": run_id, "task_id": "task-A", "project_id": "ml", "version": 3,
                "spec": {"script_path": "train.py", **spec}}

    def test_run_isolated_with_full_log_and_result_manifest(self):
        (self.project / "data.txt").write_text("local input", encoding="utf-8")
        script = self.script('''
            import json, os, sys
            from pathlib import Path
            assert os.environ.get('KOEROS_TOKEN') is None
            assert os.environ['OMP_NUM_THREADS'] == '2'
            assert os.environ['CUDA_VISIBLE_DEVICES'] == '7'
            assert Path.cwd() == Path(os.environ['KOEROS_RUN_DIR'])
            assert (Path(os.environ['KOEROS_PROJECT_DIR']) / 'data.txt').read_text() == 'local input'
            assert sys.argv[1:] == ['an argument with spaces', '--literal&arg']
            Path('model.bin').write_bytes(b'model')
            Path('result.json').write_text(json.dumps({'metrics': {'accuracy': 0.75}, 'artifacts': {'model': 'model.bin'}}))
            print('x' * 200)
            print('stderr marker', file=sys.stderr)
        ''')
        with patch.dict(os.environ, {"KOEROS_TOKEN": "must-not-pass"}):
            result = self.worker().execute(self.lease(
                args=["an argument with spaces", "--literal&arg"], output_limit=24,
                cpu_threads=2, script_sha256=hashlib.sha256(script.read_bytes()).hexdigest().upper(),
            ))
        self.assertEqual(result["status"], "succeeded", result)
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["version"], 3)
        self.assertEqual(result["worker_id"], "worker-A")
        self.assertEqual(result["args"], ["an argument with spaces", "--literal&arg"])
        self.assertEqual(result["metrics"], {"accuracy": 0.75})
        self.assertEqual(result["artifacts"], {"model": "runs/run-1/model.bin"})
        self.assertTrue(result["output_truncated"])
        self.assertIn("stderr marker", result["output_tail"])
        self.assertLessEqual(len(result["output_tail"]), 24)
        self.assertEqual(result["output_path"], "runs/run-1/output.txt")
        self.assertIn("x" * 200, (self.project / result["output_path"]).read_text())
        self.assertFalse((self.project / "model.bin").exists())
        duplicate = self.worker().execute(self.lease())
        self.assertEqual(duplicate["status"], "failed")
        self.assertIsNone(duplicate["output_path"])
        self.assertIn("x" * 200, (self.project / result["output_path"]).read_text())

    def test_timeout_and_nonzero_exit(self):
        self.script('''
            import sys, time
            print('started child')
            if sys.argv[1] == 'slow':
                time.sleep(30)
            sys.exit(7)
        ''')
        worker = self.worker()
        failed = worker.execute(self.lease(args=["fail"]))
        self.assertEqual((failed["status"], failed["exit_code"]), ("failed", 7), failed)
        timed_out = worker.execute(self.lease("run-2", args=["slow"], timeout=1))
        self.assertEqual((timed_out["status"], timed_out["exit_code"]), ("timed_out", None), timed_out)
        self.assertIn("started child", timed_out["output_tail"])
        self.assertLess(timed_out["duration_seconds"], 10)

    def test_rejects_invalid_run_ids_and_specs(self):
        script = self.script("raise AssertionError('not supposed to run')")
        worker = self.worker()
        for lease in (self.lease("../outside"), self.lease("CON"), self.lease("a/b"),
                      self.lease(script_path=str(script)), self.lease(script_path="../outside.py"),
                      self.lease(script_sha256="0" * 64), self.lease(target_worker="other"),
                      self.lease(args=[1]), self.lease(timeout=True), self.lease(output_limit=0),
                      self.lease(cpu_threads=-1), {**self.lease(), "project_id": "other"}):
            with self.subTest(lease=lease):
                result = worker.execute(lease)
                self.assertEqual(result["status"], "failed")
                self.assertIn("error", result)
                self.assertIsNone(result["output_path"])
        self.assertFalse((self.project / "runs").exists())

    def test_rejects_runs_root_redirect(self):
        self.script("raise AssertionError('not supposed to run')")
        outside = self.base / "elsewhere"
        outside.mkdir()
        redirect = self.project / "runs"
        try:
            if os.name == "nt":
                from _winapi import CreateJunction
                CreateJunction(str(outside), str(redirect))
            else:
                redirect.symlink_to(outside, target_is_directory=True)
        except (OSError, ImportError) as exc:
            self.skipTest(f"Cannot create directory redirect: {exc}")
        result = self.worker().execute(self.lease())
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["output_path"])
        self.assertEqual(list(outside.iterdir()), [])

    def test_invalid_manifest_cannot_supply_metrics_or_artifacts(self):
        self.script('''
            import sys
            from pathlib import Path
            Path('result.json').write_text(sys.argv[1])
        ''')
        worker = self.worker()
        for index, manifest in enumerate((
            '{"metrics":{"loss": true}}', '{"metrics":{"loss": 1e3000}}',
            '{"metrics":{"loss": 1},"artifacts":{"model":"../../train.py"}}',
            '{"artifacts":{"model":"missing.bin"}}',
        )):
            with self.subTest(manifest=manifest):
                result = worker.execute(self.lease(f"run-{index}", args=[manifest]))
                self.assertEqual(result["status"], "succeeded", result)
                self.assertIn("manifest_error", result)
                self.assertNotIn("metrics", result)
                self.assertNotIn("artifacts", result)

    def test_retries_finish_on_transport_loss_while_running(self):
        self.script("print('hello from child')")
        requests = []

        def respond(path, auth, payload):
            requests.append((path, auth, payload))
            if len(requests) == 1:
                return 200, self.lease()
            if len(requests) == 2:
                return None
            if len(requests) == 3:
                return 200, {}
            return 401, {}

        with coordinator(respond) as client:
            worker = self.worker(client)
            with self.assertLogs(Worker.__module__, "WARNING"):
                with self.assertRaises(CoordinatorHTTPError) as raised:
                    worker.serve(heartbeat=False)
            self.assertEqual(raised.exception.status, 401)
            self.assertEqual(list(worker.receipts.glob("*.json")), [])
        self.assertEqual([row[0] for row in requests], ["/claim", "/finish", "/finish", "/claim"])
        self.assertEqual(requests[0], ("/claim", "Bearer test-token", {"worker_id": "worker-A", "projects": ["ml"]}))
        self.assertEqual(requests[1], requests[2])
        self.assertIn("hello from child", requests[2][2]["result"]["output_tail"])

    def test_slots_execute_two_runs_in_the_same_project_concurrently(self):
        self.script('''
            import os, sys, time
            from pathlib import Path
            Path('ready').touch()
            partner = Path(os.environ['KOEROS_PROJECT_DIR']) / 'runs' / sys.argv[1] / 'ready'
            while not partner.exists():
                time.sleep(0.02)
            print('Both runs started')
        ''')
        jobs = iter((self.lease('run-a', args=['run-b'], timeout=5),
                     self.lease('run-b', args=['run-a'], timeout=5)))
        finished = {}

        def respond(path, auth, payload):
            if path == "/finish":
                finished[payload["run_id"]] = payload["result"]
                return 200, {}
            if len(finished) == 2:
                return 401, {}
            return 200, next(jobs, None)

        with coordinator(respond) as client:
            worker = Worker(client, "worker-A", {"ml": self.project}, slots=2,
                            state_dir=self.state, poll_interval=0.02)
            with self.assertRaises(CoordinatorHTTPError):
                worker.serve(heartbeat=False)
        self.assertEqual(set(finished), {"run-a", "run-b"})
        for run_id, result in finished.items():
            self.assertEqual(result["status"], "succeeded", result)
            self.assertEqual(result["output_path"], f"runs/{run_id}/output.txt")
            self.assertIn("Both runs started", result["output_tail"])

    def test_valid_json_fragment_with_truncated_http_body_is_uncertain(self):
        with coordinator(lambda *_: (200, {}, 30)) as client:
            with self.assertRaises(CoordinatorTransportError):
                client.call("finish", worker_id="worker-A", run_id="run-1", result={})

    def test_restart_replays_receipt_without_reexecuting_script(self):
        script = self.script("print('don’t repeat this run')")
        requests = []

        def respond(path, auth, payload):
            requests.append((path, auth, payload))
            if len(requests) == 1:
                return None
            return (200, {}) if path == "/finish" else (401, {})

        with coordinator(respond) as client:
            first = self.worker(client)
            receipt = first.execute_and_save(self.lease())
            with self.assertRaises(CoordinatorTransportError):
                first.deliver(receipt)
            self.assertTrue(receipt.is_file())
            script.unlink()
            restarted = self.worker(client)
            with self.assertRaises(CoordinatorHTTPError):
                restarted.serve(heartbeat=False)
            self.assertFalse(receipt.exists())
        self.assertEqual([row[0] for row in requests], ["/finish", "/finish", "/claim"])
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(requests[1][2]["result"]["status"], "succeeded")


if __name__ == "__main__":
    unittest.main()
