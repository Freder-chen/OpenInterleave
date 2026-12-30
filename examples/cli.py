"""Shared vLLM and protocol options for the interactive examples."""

import argparse

from openinterleave.protocol import PROTOCOLS, create_protocol


def parse_args(parser, system):
    parser.add_argument("--model", required=True, help="Model name served by vLLM")
    parser.add_argument("--protocol", required=True, choices=PROTOCOLS)
    parser.add_argument("--base-url", required=True, help="vLLM base URL")
    parser.add_argument("--api-key", required=True, help="vLLM API key")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--effort", help="Reasoning effort for the selected protocol")
    args = parser.parse_args()

    try:
        protocol = create_protocol(
            args.protocol, system=system, thinking=args.thinking, effort=args.effort
        )
    except ValueError as error:
        parser.error(str(error))
    return args, protocol
