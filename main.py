"""Unified Koeros launcher and task CLI."""

import argparse
import json
import logging
import os
import time
from threading import Thread

from coordinator_client import CoordinatorClient, CoordinatorHTTPError, CoordinatorProtocolError, CoordinatorTransportError
from runtime_config import RuntimeConfig, mapping, secret


def make_agent(client, config, options):
    from agent import Agent
    from llm import make_llm

    provider = options.get("provider", "deepseek")
    default_keys = {"deepseek": "DEEPSEEK_API_KEY", "openai": "OPENAI_API_KEY"}
    if not isinstance(provider, str) or provider not in default_keys:
        raise ValueError("agent.provider 必须是 deepseek 或 openai")
    api_key = secret(options.get("key_env", default_keys[provider]))
    if "model" not in options and os.getenv("KOEROS_MODEL"):
        options = {**options, "model": os.environ["KOEROS_MODEL"]}
    llm = make_llm(provider, api_key, options)
    return Agent(client, llm, config.projects(options.get("projects")))


def run_agent(agent):
    from openai import APIConnectionError, APIStatusError

    while True:
        try:
            agent.run()
        except (CoordinatorTransportError, CoordinatorProtocolError, CoordinatorHTTPError, APIConnectionError, APIStatusError) as exc:
            if isinstance(exc, CoordinatorHTTPError) and not exc.retryable:
                raise
            if isinstance(exc, APIStatusError) and exc.status_code not in (408, 429) and exc.status_code < 500:
                raise
            logging.warning("外部服务暂不可用，稍后按检查点恢复：%s", exc)
            time.sleep(2)


def start(config):
    if config.mode == "worker":
        from worker import Worker

        options = config.worker_settings()
        client = CoordinatorClient(options.pop("url"), options.pop("token"))
        Worker(client, **options).serve()
        return

    from coordinator import Coordinator, CoordinatorServer

    options = config.orchestrator_settings()
    database = options.pop("db")
    database.parent.mkdir(parents=True, exist_ok=True)
    coord = Coordinator(database, workers=options.pop("workers"), heartbeat_ttl=options.pop("heartbeat_ttl"))
    token = options.pop("token")
    with CoordinatorServer((options["host"], options["port"]), coord, token,
                           worker_tokens=options["worker_tokens"]) as server:
        settings = config.data.get("agent")
        logging.info("中央协调器监听 %s:%s", *server.server_address)
        if settings is None:
            server.serve_forever()
            return
        local_host = "127.0.0.1" if server.server_address[0] in ("", "0.0.0.0") else server.server_address[0]
        client = CoordinatorClient(f"http://{local_host}:{server.server_port}", token)
        agent = make_agent(client, config, mapping(settings, "agent"))
        thread = Thread(target=server.serve_forever, name="koeros-orchestrator", daemon=True)
        thread.start()
        try:
            run_agent(agent)
        finally:
            server.shutdown()
            thread.join()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Koeros 本地实验服务")
    parser.add_argument("--config", help="节点 JSON 配置；不指定操作时启动该节点")
    parser.add_argument("--url", default=os.getenv("KOEROS_URL", "http://127.0.0.1:7778"), help="查询与任务操作的中央地址")
    parser.add_argument("--token-env", default="KOEROS_TOKEN", help="查询与任务操作使用的中央密钥变量")
    commands = parser.add_subparsers(dest="command")
    create = commands.add_parser("create")
    create.add_argument("project_id")
    create.add_argument("content")
    create.add_argument("--criteria", type=json.loads, default=argparse.SUPPRESS)
    commands.add_parser("workers", help="列出预配置 Worker 的运行状态")
    for name in ("update", "load", "runs"):
        command = commands.add_parser(name)
        command.add_argument("task_id")
        if name == "update":
            command.add_argument("content")
            command.add_argument("--criteria", type=json.loads, default=argparse.SUPPRESS)
    options = vars(parser.parse_args(argv))
    command, url = options.pop("command"), options.pop("url")
    config_path, token_env = options.pop("config"), options.pop("token_env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        if not command:
            if not config_path:
                parser.error("启动时请指定 --config")
            start(RuntimeConfig(config_path))
        elif config_path:
            parser.error("任务操作使用 --url，不和 --config 一起使用")
        else:
            client = CoordinatorClient(url, secret(token_env))
            print(json.dumps(client.call(command, **options), ensure_ascii=False, indent=2))
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
