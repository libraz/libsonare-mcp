"""Command line: no arguments runs the stdio server; ``init`` / ``uninstall`` edit configs."""

from __future__ import annotations

import argparse
import sys

from . import __version__


def main(argv: list[str] | None = None) -> int:
    """Entry point of ``libsonare-mcp`` and ``python -m libsonare_mcp``."""
    parser = argparse.ArgumentParser(prog="libsonare-mcp", description=__doc__)
    parser.add_argument("--version", action="version", version=f"libsonare-mcp {__version__}")
    sub = parser.add_subparsers(dest="command")
    for name, verb in (("init", "Register"), ("uninstall", "Remove")):
        cmd = sub.add_parser(name, help=f"{verb} this server in MCP client configuration files.")
        cmd.add_argument(
            "--client",
            action="append",
            choices=["claude-code", "claude-desktop", "codex"],
            help="Client to configure (repeatable). Default: every client found on this machine.",
        )
    args = parser.parse_args(argv)
    if args.command is None:
        from .server import main as serve

        serve()
        return 0
    from . import install

    try:
        if args.command == "init":
            lines = install.init(args.client)
        else:
            lines = install.uninstall(args.client)
    except install.InstallError as exc:
        print(f"libsonare-mcp {args.command}: {exc}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
