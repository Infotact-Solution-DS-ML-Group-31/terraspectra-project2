"""Allow ``python -m src.cli`` invocation.

This shim re-exports the CLI entry-point so that the package can be run as:

    python -m src.cli

without needing a separate console-scripts entry in ``pyproject.toml``.
"""
# This file intentionally left minimal — the actual entry point lives in cli.py
# and is invoked via ``python -m src.cli`` directly (Python resolves cli as a
# module within the src package).
