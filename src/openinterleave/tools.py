"""Read-only async tools and their model-facing function schemas."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

_JSON_TYPES = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


@dataclass(frozen=True)
class Tool:
    """A trusted, read-only coroutine and its function schema."""

    function: dict
    handler: Callable[..., Awaitable[object]]

    def __post_init__(self):
        # A broken binding is a setup error, independent of model output.
        params = self.function["parameters"]
        fields = params.get("properties", {})
        signature = inspect.signature(self.handler)
        signature.bind(**dict.fromkeys(fields))
        if "required" in params:
            signature.bind(**dict.fromkeys(params["required"]))

    @classmethod
    def from_agent(cls, tool) -> Tool:
        """Wrap an object exposing a function schema and an async call(arguments) method."""
        schema = dict(name=tool.name, description=tool.description, parameters=tool.parameters)

        async def invoke(**arguments):
            return await tool.call(arguments)

        return cls(schema, invoke)

    async def call(self, arguments: dict) -> str:
        result = await self.handler(**arguments)
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

    @staticmethod
    def validate_arguments(function, arguments: dict):
        params = function["parameters"]
        fields = params.get("properties", {})
        required = set(params.get("required", ()))
        if not isinstance(arguments, dict) or not required <= arguments.keys() <= fields.keys():
            raise ValueError("Arguments do not match tool schema")
        for key, value in arguments.items():
            spec = fields[key]
            kind = spec.get("type")
            if (
                isinstance(kind, str)
                and kind in _JSON_TYPES
                and type(value) not in _JSON_TYPES[kind]
            ):
                raise ValueError(f"Expected {kind} for {key}")
            if "enum" in spec and value not in spec["enum"]:
                raise ValueError("Argument outside enum")
