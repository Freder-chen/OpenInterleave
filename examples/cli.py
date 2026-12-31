"""Shared setup for the interactive examples."""

import argparse

from openinterleave.protocol import PROTOCOLS, create_protocol


def tool_call_labels(runtime):
    first = runtime.session.call_count - len(runtime.tool_calls) + 1
    for number, (name, args) in enumerate(runtime.tool_calls, first):
        yield f"{number} · {name}" + ("" if args else "()")


def event_label(event):
    if event.role == "tool":
        return f"{event.call_id.removeprefix('call_')} · {event.name}"
    if event.role == "observation":
        return f"{event.name} observation"
    return "User"


def parse_args(parser: argparse.ArgumentParser, system: str):
    parser.add_argument("--model", required=True, help="Model name served by vLLM")
    parser.add_argument("--protocol", required=True, choices=PROTOCOLS)
    parser.add_argument("--base-url", required=True, help="vLLM base URL")
    parser.add_argument("--api-key", required=True, help="vLLM API key")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--effort", help="Reasoning effort for the selected protocol")
    args = parser.parse_args()

    try:
        return args, create_protocol(
            args.protocol, system=system, thinking=args.thinking, effort=args.effort
        )
    except ValueError as error:
        parser.error(str(error))
