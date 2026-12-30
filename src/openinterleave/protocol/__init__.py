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
    """Create a protocol with its own default reasoning effort."""
    return PROTOCOLS[name](system=system, thinking=thinking, effort=effort)
