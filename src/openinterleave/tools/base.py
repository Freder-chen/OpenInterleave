"""Tool schemas, argument validation and invocation."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable
from sys import float_info

_JSON_TYPES = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _validate_value(key, value, spec):
    kind = spec.get("type")
    types = _JSON_TYPES.get(kind) if isinstance(kind, str) else None
    if types and type(value) not in types:
        raise ValueError(f"Expected {kind} for {key}")
    if "enum" in spec and value not in spec["enum"]:
        raise ValueError(f"Expected one of {spec['enum']} for {key}")
    if "exclusiveMinimum" in spec and not spec["exclusiveMinimum"] < value <= float_info.max:
        raise ValueError(f"Expected {key} greater than {spec['exclusiveMinimum']}")
    if isinstance(value, list) and isinstance(spec.get("items"), dict):
        for i, item in enumerate(value):
            _validate_value(f"{key}[{i}]", item, spec["items"])


class ToolError(ValueError):
    """A tool rejection whose message is safe to show to the model and the user."""


class Tool:
    """Declare a function schema and implement call()."""

    name: str = ""
    description: str = ""
    parameters: dict = {"type": "object", "properties": {}, "additionalProperties": False}
    handler: Callable[..., Awaitable[object]] | None = None
    _function: dict | None = None

    def __init__(self, function=None, handler=None):
        # A standalone async function can also be registered without a subclass.
        if function is not None:
            self._function = function
            self.name = function.get("name")
            self.description = function.get("description", "")
            self.parameters = function.get("parameters", self.parameters)
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Expected a tool name")
        if handler is None:
            return
        self.handler = handler
        signature = inspect.signature(handler)
        signature.bind(**dict.fromkeys(self.parameters.get("properties", {})))
        if "required" in self.parameters:
            signature.bind(**dict.fromkeys(self.parameters["required"]))

    @property
    def function(self) -> dict:
        return self._function or {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    @staticmethod
    def params(required: dict, **optional) -> dict:
        """Build an object schema from required and optional fields."""
        return {
            "type": "object",
            "properties": required | optional,
            "required": list(required),
            "additionalProperties": False,
        }

    async def call(self, arguments: dict) -> str | tuple[str, tuple[str, ...]]:
        """Return text, optionally paired with a tuple of image URLs."""
        if self.handler is None:
            raise NotImplementedError("Tools without a handler must implement call()")
        result = await self.handler(**arguments)
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], tuple):
            return result
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

    def validate_arguments(self, arguments: dict):
        params = self.parameters
        fields = params.get("properties", {})
        required = set(params.get("required", ()))
        if not isinstance(arguments, dict):
            raise TypeError("Expected an object of named arguments")
        if missing := required - arguments.keys():
            raise ValueError(f"Missing arguments: {', '.join(sorted(missing))}")
        if extra := arguments.keys() - fields.keys():
            raise ValueError(f"Unknown arguments: {', '.join(sorted(extra))}")
        # Without a required list the handler can still require arguments.
        if self.handler is not None and "required" not in params:
            inspect.signature(self.handler).bind(**arguments)
        for key, value in arguments.items():
            _validate_value(key, value, fields[key])


class Wait(Tool):
    """Yield to the next event while a tool is running."""

    name = "wait"
    description = (
        "Wait for the next tool result, user message or observation. "
        "Can accompany other calls. With no pending tools, ends the turn immediately."
    )
