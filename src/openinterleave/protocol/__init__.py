from .base import ModelProtocol
from .deepseek import DeepSeekV4p1Protocol
from .qwen import Qwen3p5Protocol, Qwen3p6Protocol, Qwen3p8Protocol, Qwen3Protocol

__all__ = [
    "PROTOCOLS",
    "DeepSeekV4p1Protocol",
    "Qwen3Protocol",
    "Qwen3p5Protocol",
    "Qwen3p6Protocol",
    "Qwen3p8Protocol",
    "create_protocol",
]

PROTOCOLS = {
    "qwen3": Qwen3Protocol,
    "qwen3.5": Qwen3p5Protocol,
    "qwen3.6": Qwen3p6Protocol,
    "qwen3.8": Qwen3p8Protocol,
    "deepseek-v4.1": DeepSeekV4p1Protocol,
}


def create_protocol(
    name: str, *, system: str = "", thinking: bool = True, effort: str | int | None = None
) -> ModelProtocol:
    """Create a protocol by name. Agents default to low effort for DeepSeek."""
    protocol = PROTOCOLS.get(name)
    if protocol is None:
        raise ValueError(f"Unknown protocol {name!r}")
    if protocol is DeepSeekV4p1Protocol and thinking and effort is None:
        effort = "low"
    if effort is None:
        return protocol(system=system, thinking=thinking)
    if not thinking:
        raise ValueError("Effort requires thinking to be enabled")
    if protocol not in (Qwen3p8Protocol, DeepSeekV4p1Protocol):
        raise ValueError(f"{name} does not support reasoning effort")
    if effort == "none":
        raise ValueError("Disable thinking instead of setting effort to 'none'")
    return protocol(system=system, thinking=thinking, effort=effort)
