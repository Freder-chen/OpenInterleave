"""Tool schemas, argument validation and invocation."""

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

    @property
    def function(self) -> dict:
        return {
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
        raise NotImplementedError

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
        for key, value in arguments.items():
            _validate_value(key, value, fields[key])


class Wait(Tool):
    """Yield to the next event while a tool is running."""

    name = "wait"
    description = (
        "Wait for the next tool result, user message or observation. "
        "Can accompany other calls. With no pending tools, ends the turn immediately."
    )
