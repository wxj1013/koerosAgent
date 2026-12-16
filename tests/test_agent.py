import json
import shutil
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import Agent, SKILL_POLICIES
from coordinator_client import CoordinatorClient, CoordinatorHTTPError
from skill import Skills
from worker import Worker

from coordinator import Coordinator, CoordinatorServer


def reply(*calls):
    return SimpleNamespace(content=None, tool_calls=[
        SimpleNamespace(id=f"call-{index}", function=SimpleNamespace(name=name, arguments=json.dumps(args)))
        for index, (name, args) in enumerate(calls)
    ])


class AgentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.project = root / "project"
        self.project.mkdir()
        self.server = CoordinatorServer(("127.0.0.1", 0), Coordinator(
            root / "koeros.db", projects={"test": self.project}), "token")
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.client = CoordinatorClient(f"http://127.0.0.1:{self.server.server_port}", "token")
        self.task_id = self.client.call("create", project_id="test", content="试一个模型", criteria={
            "metric": "score", "threshold": 0.8, "comparison": "gte"})["task_id"]
        self.projects = {"test": self.project}
        self.root = root

    def loaded(self):
        return self.client.call("load", task_id=self.task_id)

    def steps(self, agent, count):
        for _ in range(count):
            self.assertTrue(agent.step(self.task_id))

    def bind(self, chat, worker_id="node-a"):
        self.client.call("heartbeat", worker_id=worker_id, projects=["test"], slots=1, running_run_ids=[])
        claim = self.client.call("agent_claim", worker_id=worker_id, projects=["test"])
        self.assertIsNotNone(claim)
        agent = Agent(self.client, SimpleNamespace(chat=chat), self.projects, worker_id=worker_id)
        agent.claim_id = claim["claim_id"]
        return agent

    def execution(self):
        return self.client.call("query", task_id=self.task_id, log="execution", limit=100)

    def test_skill_markdown_cannot_grant_extra_tools(self):
        docs = shutil.copytree(ROOT / "skills", self.root / "skills")
        doc = docs / "analysis/data-exploration.md"
        for content, error in [
            ("授权的工具：read_text，arbitrary_tool", "未经代码授权"),
            ("授权的工具：read_text，read_text", "重复"),
            ("授权的工具: read_text", "有且只有一行"),
            ("授权的工具：read_text\n授权的工具：write_text", "有且只有一行"),
        ]:
            with self.subTest(content=content):
                doc.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    Skills(docs, SKILL_POLICIES)

    def test_skill_index_recurses_and_reports_unknown_and_missing_documents(self):
        docs = self.root / "skills"
        doc = docs / "modeling/classification/tabular.md"
        doc.parent.mkdir(parents=True)
        doc.write_text("授权的工具：read_text\nprivate instructions", encoding="utf-8")
        validator = object()
        policy = {"modeling/classification/tabular": ("Tabular metadata", {"read_text"}, validator)}
        skills = Skills(docs, policy)
        self.assertEqual(skills.list_category(), {"category": "", "categories": ["modeling"], "skills": []})
        self.assertEqual(skills.list_category("modeling"), {
            "category": "modeling", "categories": ["modeling/classification"], "skills": [],
        })
        self.assertEqual(skills.list_category("modeling/classification"), {
            "category": "modeling/classification", "categories": [],
            "skills": [{"name": "modeling/classification/tabular", "description": "Tabular metadata"}],
        })
        self.assertIs(skills.get("modeling/classification/tabular").validator, validator)
        with self.assertRaisesRegex(ValueError, "未知 Skill 类别"):
            skills.list_category("modeling/../classification")
        with self.assertRaisesRegex(ValueError, "未知 Skill"):
            skills.get("modeling/classification")
        with self.assertRaisesRegex(ValueError, "未注册.*tabular.*缺少.*registered"):
            Skills(docs, {"analysis/registered": ("Unavailable", set(), validator)})

    def test_agent_only_advertises_root_then_requested_metadata_and_selected_prompt(self):
        received = []
        calls = iter([
            reply(("list_skills", {"category": "modeling"})),
            reply(("load_skill", {"name": "modeling/train-evaluate"})),
            reply(("list_skills", {"category": "analysis"})),  # disabled inside a skill
        ])

        def chat(**kwargs):
            received.append(kwargs)
            return next(calls)

        agent = self.bind(chat)
        self.steps(agent, 6)
        self.assertIn('"path": "modeling"', received[0]["hist"][0]["content"])
        for item in received[:2]:
            system = item["hist"][0]["content"]
            self.assertNotIn("建模、训练和评估", system)
            self.assertNotIn("授权的工具：", system)
        listing = json.loads(received[1]["hist"][-1]["content"])
        self.assertTrue(listing["ok"])
        self.assertEqual(listing["result"]["category"], "modeling")
        self.assertEqual([skill.get("path", skill["name"]) for skill in listing["result"]["skills"]], [
            "modeling/classification", "modeling/neural_networks", "modeling/numerical_models",
            "modeling/train-evaluate",
        ])
        selected = received[2]["hist"][0]["content"]
        self.assertIn("当前 Skill：modeling/train-evaluate", selected)
        self.assertIn("# 建模实验", selected)
        self.assertNotIn("# 数据分析", selected)
        self.assertNotIn("Skill 根类别", selected)
        self.assertNotIn("list_skills", {tool["function"]["name"] for tool in received[2]["tools"]})
        self.assertFalse(self.execution()[-1]["ok"])

    def test_dependency_refinement_restores_caller_and_its_inputs(self):
        docs = self.root / "contracts"
        for path, contract in {
            "modeling/modeling.md": {
                "name": "Modeling", "description": "Train a model",
                "inputs": {"dataset": {"type": "DatasetRef"}, "config": {"type": "string", "default": None}},
                "allow_tools": ["write_text"], "allowed_skills": ["data_processing"],
            },
            "data_processing/data_processing.md": {
                "name": "Data processing", "description": "Choose a preparation method",
            },
            "data_processing/images/images.md": {
                "name": "Images", "description": "Prepare images", "allow_tools": ["read_text"],
            },
        }.items():
            doc = docs / path
            doc.parent.mkdir(parents=True, exist_ok=True)
            doc.write_text("```json\n" + json.dumps(contract) + "\n```\n", encoding="utf-8")

        agent = Agent(self.client, None, self.projects, docs, skill_types={
            "DatasetRef": lambda value: isinstance(value, str) and value.endswith(".csv"),
        }, worker_id="node-a")
        task = {"task_id": self.task_id, "project_id": "test", "state": {"waiting": [], "version": 1}}

        def call(name, arguments):
            return agent._tool(task, name, arguments, name + str(arguments))

        with self.assertRaisesRegex(ValueError, "dataset"):
            call("load_skill", {"name": "modeling", "inputs": {"dataset": "images.png"}})
        call("load_skill", {"name": "modeling", "inputs": {"dataset": "train.csv"}})
        caller = task["state"]["skill_id"]
        with self.assertRaisesRegex(ValueError, "未授权"):
            call("call_skill", {"name": "data_processing/images"})
        call("call_skill", {"name": "data_processing"})
        self.assertEqual(call("list_skills", {})["code"], 2)
        self.assertEqual(call("load_skill", {"name": "data_processing/images"})["code"], 2)
        self.assertEqual(agent.allowed(task), {"read_text", "finish_skill", "reject_skill", "query_logs"})
        call("finish_skill", {})
        self.assertEqual(task["state"]["skill_id"], caller)
        self.assertEqual(task["state"]["skill_inputs"], {"dataset": "train.csv", "config": None})
        self.assertIn("write_text", agent.allowed(task))
        self.assertNotIn("report_task", agent.allowed(task))
        call("finish_skill", {})
        self.assertIn("report_task", agent.allowed(task))

    def test_updates_wait_for_complete_tool_batch_and_skill_tools_do_not_leak(self):
        calls = iter([
            reply(("load_skill", {"name": "analysis"})),
            reply(("write_text", {"path": "a.txt", "content": "a"}), ("write_text", {"path": "b.txt", "content": "b"})),
            reply(("list_runs", {})),  # modeling-only, even if the model asks for it
            reply(("finish_skill", {"evidence": "a.txt"})),
            reply(("reject_skill", {"reason": "没有报告"})),
            reply(("write_text", {"path": "no.txt", "content": "no"})),
        ])
        agent = self.bind(lambda **kwargs: next(calls))
        self.steps(agent, 4)  # load skill, ask for two tools, execute first tool
        self.client.call("update", task_id=self.task_id, content="先保留旧输出")
        self.steps(agent, 1)  # second write finishes the batch before the model sees the supplement
        self.assertTrue((self.project / "b.txt").exists())
        supplement = max(item["seq"] for item in self.loaded()["conversation"] if "先保留旧输出" in item["content"])
        self.assertFalse(any(item["event"] == "llm.turn" and item["seq"] > supplement for item in self.execution()))
        self.steps(agent, 2)
        self.assertIn("授权", str(self.execution()[-1].get("result")))
        self.steps(agent, 2)
        self.assertIn("Markdown", str(self.execution()[-1].get("result")))
        self.assertEqual(self.loaded()["projection"]["skill"], "analysis/data-exploration")
        self.steps(agent, 4)
        self.assertIsNone(self.loaded()["projection"]["skill"])
        self.assertFalse((self.project / "no.txt").exists())
        self.assertIn("授权", str(self.execution()[-1].get("result")))

    def test_two_worker_programs_share_project_id_and_keep_old_run_version(self):
        other_root = self.root / "other-project"
        other_root.mkdir()
        script = "import os\nfrom pathlib import Path\n(Path(os.environ['KOEROS_RUN_DIR']) / 'node.txt').write_text(os.environ['KOEROS_PROJECT_DIR'], encoding='utf-8')\n"
        for root in (self.project, other_root):
            (root / "train.py").write_text(script, encoding="utf-8")
        calls = iter([reply(("load_skill", {"name": "modeling/train-evaluate"})), reply(
            ("submit_run", {"script_path": "train.py", "target_worker": "node-a"}),
            ("submit_run", {"script_path": "train.py", "target_worker": "node-b"}),
        )])
        agent = self.bind(lambda **kwargs: next(calls))
        self.steps(agent, 5)
        worker_a = Worker(self.client, "node-a", self.projects, state_dir=self.root / "receipts")
        worker_b = Worker(self.client, "node-b", {"test": other_root}, state_dir=self.root / "receipts")
        claims = [worker.claim() for worker in (worker_a, worker_b)]
        self.assertNotEqual(claims[0]["run_id"], claims[1]["run_id"])
        self.client.call("update", task_id=self.task_id, content="下次用新阈值", criteria={
            "metric": "score", "threshold": 0.9, "comparison": "gte"})
        workers = (worker_a, worker_b)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda pair: pair[0].execute(pair[1]), zip(workers, claims)))
        for worker, lease, root, result in zip(workers, claims, (self.project, other_root), results):
            self.assertEqual(result["status"], "succeeded", result)
            self.assertEqual((root / "runs" / lease["run_id"] / "node.txt").read_text(encoding="utf-8"), str(root))
            self.client.call("finish", worker_id=worker.worker_id, run_id=lease["run_id"], result=result)
        self.steps(agent, 1)
        loaded = self.loaded()
        self.assertEqual(loaded["projection"]["version"], 2)
        self.assertEqual(loaded["projection"]["criteria"]["threshold"], 0.9)
        self.assertTrue(any("下次用新阈值" in item["content"] for item in loaded["conversation"]))
        self.assertEqual([run["version"] for run in self.client.call("runs", task_id=self.task_id)], [1, 1])

    def test_worker_claim_handoff_waits_for_full_batch_and_records_report(self):
        from threading import Event

        (self.project / "train.py").write_text("""import json, os
from pathlib import Path
out = Path(os.environ["KOEROS_RUN_DIR"])
(out / "model.bin").write_bytes(b"model")
(out / "result.json").write_text(json.dumps({"metrics":{"score":0.7},"artifacts":{"model":"model.bin"}}))
""", encoding="utf-8")
        workers = {node: Worker(self.client, node, self.projects, state_dir=self.root / "receipts")
                   for node in ("node-a", "node-b", "node-c")}
        for worker in workers.values():
            worker.heartbeat()

        def claim(node):
            return self.client.call("agent_claim", worker_id=node, projects=["test"])

        first = claim("node-a")
        with self.assertRaises(CoordinatorHTTPError) as denied:
            self.client.call("agent_load", worker_id="node-b", task_id=self.task_id, claim_id=first["claim_id"])
        self.assertEqual(denied.exception.status, 409)
        calls = iter([reply(("load_skill", {"name": "modeling/train-evaluate"})), reply(
            ("submit_run", {"script_path": "train.py", "target_worker": "node-b"}),
            ("submit_run", {"script_path": "train.py", "target_worker": "node-c"}),
        )])
        stop = Event()
        agent = Agent(self.client, SimpleNamespace(chat=lambda **kwargs: next(calls)), self.projects, worker_id="node-a")
        self.assertTrue(agent.run_claim(stop))
        self.assertEqual(self.loaded()["status"], "waiting")
        self.assertIsNone(next(row for row in self.client.call("workers")
                               if row["worker_id"] == "node-a")["active_agent_claim"])
        successful = workers["node-b"].claim()
        result = workers["node-b"].execute(successful)
        self.assertEqual(result["status"], "succeeded")
        self.client.call("finish", worker_id="node-b", run_id=successful["run_id"], result=result)
        self.assertIsNone(claim("node-b"))
        cancelled = workers["node-c"].claim()
        self.client.call("finish", worker_id="node-c", run_id=cancelled["run_id"], result={"status": "cancelled"})

        with ThreadPoolExecutor(max_workers=2) as pool:
            claims = dict(zip(("node-b", "node-c"), pool.map(claim, ("node-b", "node-c"))))
        owners = [node for node, lease in claims.items() if lease is not None]
        self.assertEqual(len(owners), 1)
        calls = iter([reply(("finish_skill", {"evidence": successful["run_id"]})),
                      reply(("report_task", {"objective": "Test model", "status": 0,
                                            "conclusion": "Below threshold", "next_step": "Compare models"}))])
        agent = Agent(self.client, SimpleNamespace(chat=lambda **kwargs: next(calls)), self.projects, worker_id=owners[0])
        self.assertTrue(agent.run_claim(stop))
        loaded = self.loaded()
        self.assertEqual(loaded["status"], "done")
        report, = loaded["reports"]
        self.assertEqual(report["worker_id"], owners[0])
        self.assertEqual(report["conclusion"], "Below threshold")
        self.assertGreaterEqual(report["stage_elapsed_seconds"], 0)
        self.assertIsNone(claim("node-a"))

    def test_worker_result_survives_agent_restart_and_can_be_accepted(self):
        (self.project / "train.py").write_text('''import json, os
from pathlib import Path
out = Path(os.environ["KOEROS_RUN_DIR"])
(out / "model.bin").write_bytes(b"model")
(out / "result.json").write_text(json.dumps({"metrics":{"score":0.7},"artifacts":{"model":"model.bin"}}))
''', encoding="utf-8")
        calls = iter([reply(("load_skill", {"name": "modeling/train-evaluate"})),
                      reply(("submit_run", {"script_path": "train.py", "target_worker": "node-a"}))])
        self.steps(self.bind(lambda **kwargs: next(calls)), 4)
        self.assertEqual(self.loaded()["status"], "waiting")
        self.assertIsNone(self.client.call("claim", worker_id="node-b", projects=["test"]))
        worker = Worker(self.client, "node-a", self.projects, state_dir=self.root / "receipts")
        lease = worker.claim()
        result = worker.execute(lease)
        self.assertEqual(result["status"], "succeeded", result)
        self.client.call("finish", worker_id="node-a", run_id=lease["run_id"], result=result)
        calls = iter([reply(("finish_skill", {"evidence": lease["run_id"]})),
                      reply(("report_task", {"objective": "记录结果", "status": 1,
                                            "conclusion": "未达标", "next_step": "换特征"}))])
        self.steps(self.bind(lambda **kwargs: next(calls)), 5)
        self.assertEqual(self.loaded()["status"], "done")
        run = self.client.call("runs", task_id=self.task_id)[0]
        self.assertEqual(run["expectation"], "not_met")
        self.assertEqual(run["result"]["metrics"]["score"], 0.7)
        self.assertTrue((self.project / run["result"]["artifacts"]["model"]).exists())
        self.assertEqual(self.loaded()["projection"]["final"]["status"], 1)

    def test_sync_call_after_async_is_rejected_without_running(self):
        (self.project / "train.py").write_text("print('go')\n", encoding="utf-8")
        calls = iter([
            reply(("load_skill", {"name": "modeling/train-evaluate"})),
            reply(("submit_run", {"script_path": "train.py"}),
                  ("write_text", {"path": "late.txt", "content": "no"})),
        ])
        self.steps(self.bind(lambda **kwargs: next(calls)), 5)
        self.assertEqual(self.loaded()["status"], "waiting")
        self.assertFalse((self.project / "late.txt").exists())
        self.assertIn("同步工具", str(self.execution()[-1]["result"]))

    def test_custom_async_kind_blocks_claim_until_the_whole_batch_settles(self):
        self.server.coordinator.async_kinds.add("probe")
        self.client.call("heartbeat", worker_id="node-a", projects=["test"], slots=1, running_run_ids=[])
        self.client.call("heartbeat", worker_id="node-b", projects=["test"], slots=1, running_run_ids=[])
        claim = self.client.call("agent_claim", worker_id="node-a", projects=["test"])
        fields = {"worker_id": "node-a", "claim_id": claim["claim_id"], "task_id": self.task_id,
                  "project_id": "test", "batch_id": "batch-1", "turn_id": "turn-1"}
        self.client.call("agent_record", **fields, receipt="skill-select", entries=[{
            "kind": "execution", "event": "skill.activated",
            "fields": {"action": "select", "skill": "modeling", "skill_id": "skill-1", "inputs": {}},
        }])
        for job_id in ("job-1", "job-2"):
            self.client.call("agent_submit", **fields, kind="probe", job_id=job_id, spec={"note": job_id})
        self.client.call("agent_release", **fields)
        self.assertIsNone(self.client.call("agent_claim", worker_id="node-b", projects=["test"]))
        self.assertEqual(self.client.call("async_finish", job_id="job-1", result={"status": "succeeded"}), {})
        self.assertIsNone(self.client.call("agent_claim", worker_id="node-b", projects=["test"]))
        self.client.call("async_finish", job_id="job-2", result={"status": "failed"})
        from coordinator import Coordinator
        reloaded = Coordinator(self.root / "koeros.db", projects={"test": self.project})
        restored = reloaded.load({"task_id": self.task_id})
        self.assertEqual(restored["projection"]["skill"], "modeling")
        self.assertEqual(restored["pending_batch"]["batch_id"], "batch-1")
        self.assertEqual({job["job_id"] for job in restored["pending_batch"]["jobs"]}, {"job-1", "job-2"})
        taken = self.client.call("agent_claim", worker_id="node-b", projects=["test"])
        self.assertEqual(taken["task_id"], self.task_id)


if __name__ == "__main__":
    unittest.main()
