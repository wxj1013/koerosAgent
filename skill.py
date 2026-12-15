"""Index repo-local Skill docs by their slash-separated paths, without granting tools."""

from dataclasses import dataclass, field
from pathlib import Path
import json
import re

from arguments import JSON_TYPES, validate_arguments


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    prompt: str
    tools: tuple
    validator: object
    title: str = ""
    inputs: dict = field(default_factory=dict)
    allowed_skills: tuple = ()
    result: str | None = None

    def bind(self, arguments, types):
        required = [key for key, spec in self.inputs.items() if "default" not in spec]
        return validate_arguments(arguments, self.inputs, required, types)


class Skills:
    def __init__(self, directory, policies, *, aliases=None, tools=(), results=None, types=None):
        root = Path(directory).resolve()
        docs = {}

        def scan(folder):
            for path in sorted(folder.iterdir()):
                # A linked file/directory must not stand in for a registered document.
                if path.is_symlink() or path.resolve() != path:
                    raise ValueError(f"Skill 目录不允许链接: {path.relative_to(root).as_posix()}")
                if path.is_dir():
                    scan(path)
                elif path.suffix.lower() == ".md" and path.is_file():
                    relative = path.relative_to(root)
                    name = (relative.parent if relative.stem == relative.parent.name
                            else relative.with_suffix("")).as_posix()
                    if name in docs:
                        raise ValueError(f"重复 Skill 文档: {name}")
                    docs[name] = path

        scan(root)
        contents = {name: path.read_text(encoding="utf-8") for name, path in docs.items()}
        structured = {name for name, content in contents.items() if content.startswith("```json\n")}
        unknown = docs.keys() - policies.keys() - structured
        missing = policies.keys() - docs.keys() if not structured else set()
        if unknown or missing:
            errors = []
            if unknown:
                errors.append("未注册 Skill 文档: " + ", ".join(sorted(unknown)))
            if missing:
                errors.append("缺少 Skill 文档: " + ", ".join(sorted(missing)))
            raise ValueError("；".join(errors))

        self._aliases = dict(aliases or {})
        self._aliases = {key: value for key, value in self._aliases.items() if key not in docs}
        if not structured and set(self._aliases.values()) - docs.keys():
            raise ValueError("Skill 别名冲突或指向未注册的 Skill")
        self._aliases = {key: value for key, value in self._aliases.items() if value in docs}
        self.types = dict(types or {})
        self._by_name = {}
        self._categories = {"": set()}
        self._members = {"": []}
        for name, path in sorted(docs.items()):
            prompt = contents[name]
            if name in structured:
                self._by_name[name] = self._parse(name, prompt, docs, tools, results or {})
            else:
                description, allowed, validator = policies[name]
                lines = re.findall(r"^授权的工具：[ \t]*(.*)$", prompt, re.MULTILINE)
                if len(lines) != 1:
                    raise ValueError(f"Skill {name} 必须有且只有一行「授权的工具：」")
                grants = tuple(part.strip() for part in re.split(r"[,，]", lines[0]) if part.strip())
                if len(set(grants)) != len(grants) or not set(grants).issubset(allowed):
                    raise ValueError(f"Skill {name} 声明了重复或未经代码授权的工具")
                self._by_name[name] = Skill(name, description, prompt, grants, validator)

            parent = ""
            for part in name.split("/")[:-1]:
                category = f"{parent}/{part}" if parent else part
                self._categories[parent].add(category)
                self._categories.setdefault(category, set())
                self._members.setdefault(category, [])
                parent = category
            self._members[parent].append(name)
            if name in structured:
                self._members.setdefault(name, [])
                self._categories.setdefault(name, set())

    def _parse(self, path, document, docs, tools, results):
        raw, separator, prompt = document[len("```json\n"):].partition("\n```")
        if not separator:
            raise ValueError(f"Skill {path} 缺少 JSON 契约结束标记")
        contract = json.loads(raw)
        if not isinstance(contract, dict) or contract.keys() - {
            "name", "description", "inputs", "allow_tools", "allowed_skills", "result"
        }:
            raise ValueError(f"Skill {path} 的契约字段无效")
        for key in ("name", "description"):
            if not isinstance(contract.get(key), str) or not contract[key].strip():
                raise ValueError(f"Skill {path} 需要非空的 {key}")
        for key, choices in (("allow_tools", tools), ("allowed_skills", docs)):
            entries = contract.get(key, [])
            if (not isinstance(entries, list)
                    or any(not isinstance(entry, str) or entry not in choices for entry in entries)
                    or len(entries) != len(set(entries))):
                raise ValueError(f"Skill {path} 的 {key} 包含重复或未注册项")
        inputs = contract.get("inputs", {})
        if not isinstance(inputs, dict):
            raise ValueError(f"Skill {path} 的 inputs 必须是对象")
        for key, spec in inputs.items():
            if (not key.isidentifier() or not isinstance(spec, dict)
                    or spec.keys() - {"type", "default", "description"}
                    or not isinstance(spec.get("type"), str)
                    or spec["type"] not in JSON_TYPES.keys() | self.types.keys()
                    or "description" in spec and not isinstance(spec["description"], str)
                    or "default" in spec and spec["default"] is not None):
                raise ValueError(f"Skill {path} 的输入声明无效: {key}")
        result = contract.get("result")
        if result is not None and (not isinstance(result, str) or result not in results):
            raise ValueError(f"Skill {path} 的 result 未注册")
        return Skill(path, contract["description"], prompt.lstrip("\n"), tuple(contract.get("allow_tools", [])),
                     results.get(result), contract["name"], inputs, tuple(contract.get("allowed_skills", [])), result)

    def get(self, name):
        canonical_name = self._aliases.get(name, name)
        if canonical_name not in self._by_name:
            raise ValueError(f"未知 Skill: {name}")
        return self._by_name[canonical_name]

    def list_category(self, category=""):
        """Return immediate child category IDs and Skill metadata, never instructions."""
        if category not in self._categories:
            raise ValueError(f"未知 Skill 类别: {category}")
        return {"category": category,
                "categories": sorted(self._categories[category] - self._by_name.keys()),
                "skills": [self.metadata(name) for name in self._members[category]]}

    def metadata(self, name):
        skill = self.get(name)
        if skill.title:
            return {"path": skill.name, "name": skill.title, "description": skill.description, "inputs": skill.inputs}
        return {"name": skill.name, "description": skill.description}
