"""Validate JSON arguments for tools and Skill calls."""

import math


JSON_TYPES = {
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: type(value) is int,
    "number": lambda value: type(value) is int or (type(value) is float and math.isfinite(value)),
    "boolean": lambda value: type(value) is bool,
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "null": lambda value: value is None,
}


def validate_arguments(arguments, properties, required, registered_types=None):
    if not isinstance(arguments, dict) or set(required) - arguments.keys() or arguments.keys() - properties.keys():
        raise ValueError("调用参数不匹配")
    types = {**JSON_TYPES, **(registered_types or {})}

    def matches(value, spec):
        if value is None and "default" in spec and spec["default"] is None:
            return True
        check = types.get(spec["type"])
        if check is None or not check(value):
            return False
        if "enum" in spec and value not in spec["enum"]:
            return False
        return "items" not in spec or all(matches(item, spec["items"]) for item in value)

    for key, value in arguments.items():
        if not matches(value, properties[key]):
            raise ValueError(f"调用参数类型或取值不正确: {key}")
    return {**{key: spec["default"] for key, spec in properties.items() if "default" in spec}, **arguments}
