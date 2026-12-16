# Koeros 实验 Agent

每套 Koeros 部署运行 **一个中央协调器（Orchestrator）**，可连接多个独立 Worker。协调器调度任务及训练作业，Agent Loop 和模型调用运行在启用 `agent` 的 Worker。协调器的 SQLite 数据库放本机磁盘，Worker 通过 HTTP 访问。需要 Python 3.10+，启用 Agent 的 Worker 还需安装 `openai`。

## 统一启动

从工作区根目录执行。复制或修改 [中央配置示例](<orchestrator.example.json>) 和 [Worker 配置示例](<worker.example.json>)。相对路径以各自配置文件所在目录为准。

```powershell
python KoerosAgent/main.py --config KoerosAgent/orchestrator.example.json
python KoerosAgent/main.py --config KoerosAgent/worker.example.json
```

- **中央** `mode: orchestrator`：在 `workers` 中预配每个节点的 `worker_id`、获准项目 ID 和独立密钥的环境变量名。示例要求中央终端设置 `KOEROS_TOKEN`、`KOEROS_NODE_A_TOKEN` 和 `KOEROS_NODE_B_TOKEN`。三个值必须不同，默认 `heartbeat_ttl` 是 15 秒。升级时把原中央配置的 `agent` 段移到 Worker，项目目录统一使用 Worker 顶层的 `projects`。Agent 接手还要在中央配置 `projects`，把项目 ID 映射到协调器可见的项目目录；日志写在该目录的 `log/` 下，更换目录需要重启。
- **Worker** `mode: worker`：填中央 `url`、自己的 `worker_id`、项目在本机的目录和可用并发 `slots`。示例的 `KOEROS_WORKER_TOKEN` **值**必须与中央为 `node-a` 设置的 `KOEROS_NODE_A_TOKEN` 相同。每个正在运行的实例使用不同的 Worker ID；`heartbeat_interval` 默认 3 秒，应明显小于中央 TTL。可用 `device` 字符串设置 CUDA 可见设备，例如 `"0"`。
- **模型**：Worker 示例启用了 DeepSeek Agent。在 Worker 终端设置 `DEEPSEEK_API_KEY` 并安装 `openai`。删除 Worker 的 `agent` 段即可将它作为纯训练节点。
- 默认仅监听回环地址。跨机器时可用 VPN、SSH 隧道或 TLS 反代。不要把明文 HTTP 暴露到公网，也不要把令牌值写进配置或提交到 Git。

### 使用 OpenAI / ChatGPT 系列模型

Worker 配置的 `agent` 段可以改用 `"provider": "openai"`：

```json
{"provider":"openai","model":"gpt-4.1","key_env":"OPENAI_API_KEY"}
```

设置 `OPENAI_API_KEY`，填入你的 API 项目可用、支持工具调用的模型 ID。接入的是 OpenAI API，不是 ChatGPT 网页账号或订阅。默认提供商是 `deepseek`。`reasoning_effort` 可选，仅用于支持该参数的模型。

## 监控和任务操作

```powershell
python KoerosAgent/main.py workers
python KoerosAgent/main.py create chess '跑一个基线，记录指标和模型'
python KoerosAgent/main.py update TASK_ID '补充：用固定验证集'
python KoerosAgent/main.py load TASK_ID
python KoerosAgent/main.py runs TASK_ID
```

命令使用 `KOEROS_TOKEN` 连接中央，远端可加 `--url`（放在子命令前）。监控平台可调用同一个 `POST /workers`，JSON 请求体为 `{}`，响应是 Worker 列表。未启动过的预配置 Worker 也在列表中；统计 `online: true` 即得到在线数。

| 字段 | 含义 |
| --- | --- |
| `online` / `status` | 心跳未超时才算在线；状态为 `idle`、`busy` 或 `offline`。 |
| `last_seen`、`slots` | 中央收到的最近心跳时间（UTC Unix 秒；从未上报为 `null`）、最新槽数。 |
| `projects`、`reported_projects` | 中央允许的项目与 Worker 最近声明的本机项目。 |
| `active_runs` | 中央仍登记为已领取的作业，含 `run_id`、`task_id`、`project_id` 和领取至今的 `elapsed_seconds`；历史作业无领取时间时为 `null`。 |
| `active_agent_claim` | 正由该 Worker 推进的 Agent 任务及领取 ID，空闲时为 `null`。 |
| `reported_running_run_ids` | 最近一次心跳中 Worker 自报的执行作业，可与 `active_runs` 对照。 |

Worker 未在线不能领取新作业。失联不等于运行已经停止，不会自动释放、重派或重跑；已落盘的完成回报可在 Worker 重启后重放。监控查询目前使用中央密钥，尚未实现监控专用只读账号。

`create` / `update` 支持 `--criteria`，例如 JSON `{"metric":"accuracy","threshold":0.8,"comparison":"gte"}`。省略则保留原口径，`update` 显式传 `null` 则清除。无结构化口径时达标状态为 `unknown`。用户补充在当前工具批次全部完成之后插入，不会更改已提交作业的要求版本。

## Skill 与作业

- `skills/` 按目录递归索引，例如 `analysis/data-exploration`、`modeling/train-evaluate`。模型先看顶层分类，用 `list_skills` 按分类查看子目录和 Skill 简介；只在激活一个 Skill 后，才把它的 Markdown 正文放进模型上下文。
- Markdown 的 `授权的工具：` 只能列出代码允许的工具。验收规则在代码中；结束或放弃立即收回权限。数据分析交付独立目录内的非空报告；建模交付本次 Skill、当前要求版本的成功运行及有效指标、模型文件。有效实验即使未达标也可交付。
- Worker 子进程里，`KOEROS_PROJECT_DIR` 指向项目输入，`KOEROS_RUN_DIR` 指向独立输出目录。可在输出目录写 `result.json`，例如 `{"metrics":{"accuracy":0.7},"artifacts":{"model":"model.bin"}}`。完整输出留在执行节点。子进程不是沙箱，只运行可信项目。
- 同一个项目 ID 可映射到多个节点。代码和数据须预先共享挂载或自行同步，不支持自动同步、分布式梯度训练或源文件并发合并。入口脚本哈希不等于代码和数据版本快照。输出引用由 Worker ID 和项目相对路径组成。

## 三类记录

协调器是唯一写入者。三类日志都在项目目录的 `log/` 下，每个任务一个 JSONL：`log/core/<task_id>.jsonl`、`log/conversation/<task_id>.jsonl`、`log/execution/<task_id>.jsonl`。SQLite 只保留队列、领取、心跳和异步作业。更换项目目录就是更换上下文，需要重启进程。

- **核心日志**：回报中的目标、状态、结论、下一步、产物和计时。`load TASK_ID` 的 `reports` 仍给出这些回报。
- **对话**：用户要求、补充、模型回复、异步批次结果和回报结论。
- **执行明细**：每次工具调用、Skill 装卸、领取释放和异步作业提交与终态。模型默认只看到当前阶段、对话和刚结束的批次；更早的明细用 `query_logs` 按任务查询。

`load` 在中央配置了项目目录时还会返回 `projection`（当前 Skill、父链、等待批次）和 `conversation`。异步作业不限于 `submit_run`：同一轮可以先做同步工具再提交若干异步作业，登记后释放 Worker；整批进入终态后才重新派人接手。`runs TASK_ID` 仍查询 Python 作业的配置、要求版本、节点、状态、指标、产物和达标判断。

验证：进入 `KoerosAgent` 后执行 `python -m unittest discover -s tests -p "test_*.py"`。
