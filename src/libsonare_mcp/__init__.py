"""MCP server for audio analysis, DSP, mastering, MIDI and music theory."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("libsonare-mcp")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0"
