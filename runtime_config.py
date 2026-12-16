"""Koeros profiles have a single mode; all relative paths are profile-relative."""

import json
import math
import os
import re
from pathlib import Path


ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
TOKEN = re.compile(r"[\x21-\x7e]+")
ENV = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} 必须是 JSON 对象")
    return value


def ident(value, name):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError(f"{name} 必须是字母、数字、点、下划线或短横线组成的 ID")
    return value


def number(value, name, *, integer=False):
    if (type(value) not in (int, float) or (integer and type(value) is not int)
            or (type(value) is float and not math.isfinite(value)) or not 0 < value <= 2**53 - 1):
        raise ValueError(f"{name} 必须是正{'整数' if integer else '数'}")
    return value


def secret(name):
    if not isinstance(name, str) or not ENV.fullmatch(name):
        raise ValueError("token_env 必须是环境变量名")
    token = os.getenv(name)
    if not token or not TOKEN.fullmatch(token):
        raise ValueError(f"设置环境变量 {name}；密钥须为非空、无空格的可打印 ASCII")
    return token


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("配置 JSON 中有重复字段")
    return result


class RuntimeConfig:
    def __init__(self, filename):
        self.file = Path(filename).expanduser().resolve()
        self.data = mapping(json.loads(self.file.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique), "配置")
        self.mode = self.data.get("mode")
        if self.mode not in ("orchestrator", "worker"):
            raise ValueError("mode 必须是 orchestrator 或 worker")

    def path(self, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("目录或文件路径不能为空")
        return (self.file.parent / Path(value).expanduser()).resolve()

    def projects(self, data):
        result = {ident(name, "项目 ID"): self.path(path)
                  for name, path in mapping(data, "projects").items()}
        if not result or any(not path.is_dir() for path in result.values()):
            raise ValueError("projects 必须映射到至少一个已存在的项目目录")
        return result

    def worker_settings(self):
        data = self.data
        if not isinstance(data.get("url"), str):
            raise ValueError("worker 配置需要中央 url")
        token_env = data.get("token_env", "KOEROS_WORKER_TOKEN")
        device = data.get("device")
        if device is not None and (not isinstance(device, str) or "\x00" in device):
            raise ValueError("device 必须是 CUDA_VISIBLE_DEVICES 字符串")
        return dict(url=data["url"], token=secret(token_env), worker_id=ident(data.get("worker_id"), "worker_id"),
                    projects=self.projects(data.get("projects")), slots=number(data.get("slots", 1), "slots", integer=True),
                    device=device, state_dir=self.path(data["state_dir"]) if "state_dir" in data else None,
                    poll_interval=number(data.get("poll_interval", 2), "poll_interval"),
                    heartbeat_interval=number(data.get("heartbeat_interval", 3), "heartbeat_interval"), secret_env=(token_env,))

    def orchestrator_settings(self):
        data = self.data
        if "agent" in data:
            raise ValueError("请将 agent 配置移到 Worker")
        workers, worker_tokens = {}, {}
        token = secret(data.get("token_env", "KOEROS_TOKEN"))
        for key, item in mapping(data.get("workers", {}), "workers").items():
            node = ident(key, "Worker ID")
            item = mapping(item, f"Worker {node}")
            projects = item.get("projects")
            if not isinstance(projects, list) or not projects:
                raise ValueError(f"Worker {node} 必须配置非空的 projects 列表")
            workers[node] = [ident(project, "项目 ID") for project in projects]
            worker_tokens[node] = secret(item.get("token_env"))
        if len(set(worker_tokens.values()) | {token}) != len(worker_tokens) + 1:
            raise ValueError("中央密钥和各 Worker 密钥必须不同")
        projects = self.projects(data["projects"]) if "projects" in data else None
        host = data.get("host", "127.0.0.1")
        port = number(data.get("port", 7778), "port", integer=True)
        if not isinstance(host, str) or not host or port > 65535:
            raise ValueError("无效的中央监听地址")
        return dict(host=host, port=port, token=token, workers=workers, worker_tokens=worker_tokens,
                    projects=projects, db=self.path(data.get("database", "koeros.db")),
                    heartbeat_ttl=number(data.get("heartbeat_ttl", 15), "heartbeat_ttl"))
