"""Discoverable command line entry point of the ANSON pipeline (``python -m uqbench <stage>``)."""

from __future__ import annotations

import argparse
import importlib
import sys

COMMANDS = {
    "pipeline": ("data", "generate", "replay", "evaluate"),
    "labeling": ("regrade", "extract", "local"),
    "blackbox": ("batch", "blackbox-evaluate"),
}
STAGES = {
    name: f"uqbench.{group}.{name.removeprefix(group + '-')}" for group, names in COMMANDS.items() for name in names
}


def main() -> None:
    description = "ANSON pipeline. Available stages:\n" + "\n".join(
        f"  {group}: {', '.join(names)}" for group, names in COMMANDS.items()
    )
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=sorted(STAGES), help="use STAGE --help for stage options")
    args = parser.parse_args(sys.argv[1:2])
    remainder = sys.argv[2:]
    # Stage parsers own all options after the stage name, including --help.
    sys.argv = [f"uqbench {args.stage}", *remainder]
    importlib.import_module(STAGES[args.stage]).main()
