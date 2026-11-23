"""Input path resolution, the output directory, auto-naming and atomic writes.

Paths are the identifiers tools exchange. Inputs may live anywhere readable; outputs
never replace an existing file unless the caller passes ``overwrite``. Auto-named
outputs are reserved with ``O_CREAT | O_EXCL`` so concurrent calls cannot pick the
same name, and every write goes to a temporary file first and lands with ``os.replace``.
A write inside ``cancel_scope`` does not land once the scope's event is set.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from urllib.parse import unquote, urlparse

from .errors import ToolError, canceled

OUTPUT_DIR_ENV = "SONARE_MCP_OUTPUT_DIR"


def _check_text(tool: str, raw: str) -> None:
    try:
        raw.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ToolError(
            f"{tool}: the path contains an unpaired surrogate character; pass valid UTF-8 text."
        ) from exc


def expand(tool: str, raw: str) -> Path:
    """Expand ``~``, ``file://`` URIs and cwd-relative paths into an absolute path."""
    _check_text(tool, raw)
    text = raw.strip()
    if not text:
        raise ToolError(f"{tool}: the path is empty; pass a file path.")
    if text.startswith("file://"):
        text = unquote(urlparse(text).path)
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return Path(os.path.normpath(path))


def resolve_input(tool: str, raw: str) -> Path:
    """Resolve an input path that must name an existing readable file."""
    path = expand(tool, raw)
    if not path.exists():
        raise ToolError(
            f"{tool}: no such file: {path}. Check the path (relative paths resolve "
            f"against {Path.cwd()})."
        )
    if not path.is_file():
        raise ToolError(f"{tool}: not a regular file: {path}. Pass a file, not a directory.")
    if not os.access(path, os.R_OK):
        raise ToolError(f"{tool}: the file is not readable: {path}. Check its permissions.")
    return path


def _unwritable(tool: str, directory: Path, exc: OSError) -> ToolError:
    return ToolError(
        f"{tool}: cannot write to {directory} ({exc.strerror or exc}). Pass an output in a "
        f"writable directory, or set {OUTPUT_DIR_ENV}."
    )


def output_dir(tool: str) -> Path:
    """Directory auto-named outputs go to, created on first use.

    ``SONARE_MCP_OUTPUT_DIR``, else ``<cwd>/sonare-out`` when the cwd is writable and not
    the filesystem root, else ``~/Music/libsonare-mcp``.
    """
    env = os.environ.get(OUTPUT_DIR_ENV)
    if env:
        directory = Path(env).expanduser()
    else:
        cwd = Path.cwd()
        if cwd != Path(cwd.anchor) and os.access(cwd, os.W_OK):
            directory = cwd / "sonare-out"
        else:
            directory = Path.home() / "Music" / "libsonare-mcp"
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(
            f"{tool}: cannot create the output directory {directory} ({exc.strerror}). "
            f"Set {OUTPUT_DIR_ENV} or pass an explicit 'output' path."
        ) from exc
    return directory


def _candidate(directory: Path, stem: str, tag: str, ext: str, n: int) -> Path:
    suffix = "" if n == 1 else f"-{n}"
    return directory / f"{stem}.{tag}{suffix}.{ext.lstrip('.')}"


def suggest_name(tool: str, stem: str, tag: str, ext: str, directory: Path | None = None) -> Path:
    """The first free auto-name, without reserving it (for error messages)."""
    directory = directory or output_dir(tool)
    n = 1
    while _candidate(directory, stem, tag, ext, n).exists():
        n += 1
    return _candidate(directory, stem, tag, ext, n)


def reserve_name(tool: str, stem: str, tag: str, ext: str, directory: Path | None = None) -> Path:
    """Reserve ``<stem>.<tag>[-N].<ext>`` by creating it empty with ``O_EXCL``."""
    directory = directory or output_dir(tool)
    n = 1
    while True:
        path = _candidate(directory, stem, tag, ext, n)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            n += 1
            continue
        except OSError as exc:
            raise _unwritable(tool, directory, exc) from exc
        os.close(fd)
        return path


class OutputPath:
    """A resolved output destination; ``reserved`` means it was auto-named and is empty.

    ``replace`` allows the write to land over a file that exists by then; without it a
    file that appeared after the check is refused rather than replaced.
    """

    def __init__(self, path: Path, reserved: bool, *, replace: bool) -> None:
        self.path = path
        self.reserved = reserved
        self.replace = replace

    def release(self) -> None:
        """Drop an unused reservation (dry runs and failed writes)."""
        if self.reserved and self.path.exists() and self.path.stat().st_size == 0:
            self.path.unlink()


def resolve_output(
    tool: str,
    output: str | None,
    *,
    stem: str,
    tag: str,
    ext: str,
    overwrite: bool,
    reserve: bool = True,
) -> OutputPath:
    """Resolve an explicit ``output`` or reserve an auto-name in the output directory."""
    if output is None:
        if not reserve:
            return OutputPath(suggest_name(tool, stem, tag, ext), reserved=False, replace=False)
        return OutputPath(reserve_name(tool, stem, tag, ext), reserved=True, replace=True)
    path = expand(tool, output)
    if path.is_dir():
        raise ToolError(f"{tool}: output {path} is a directory; pass a file path.")
    if path.exists() and not overwrite:
        free = suggest_name(tool, stem, tag, ext)
        raise ToolError(
            f"{tool}: output {path} already exists. Pass overwrite: true to replace it, "
            f"or omit 'output' to write to {free}."
        )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(
            f"{tool}: cannot create {path.parent} ({exc.strerror}). Pass an output in a "
            "writable directory."
        ) from exc
    return OutputPath(path, reserved=False, replace=overwrite)


_scope = threading.local()


@contextlib.contextmanager
def cancel_scope(event: threading.Event) -> Iterator[None]:
    """Refuse every write this thread makes once ``event`` is set."""
    previous = getattr(_scope, "event", None)
    _scope.event = event
    try:
        yield
    finally:
        _scope.event = previous


def _refuse_if_canceled(tool: str) -> None:
    event = getattr(_scope, "event", None)
    if event is not None and event.is_set():
        raise canceled(tool)


def _temp_sibling(tool: str, path: Path) -> Path:
    """Create an empty hidden sibling of ``path`` with the umask's file mode."""
    while True:
        tmp = path.with_name(f".{path.stem}.{secrets.token_hex(4)}{path.suffix}")
        try:
            fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
        except FileExistsError:
            continue
        except OSError as exc:
            raise _unwritable(tool, path.parent, exc) from exc
        os.close(fd)
        return tmp


def _exists(tool: str, path: Path) -> ToolError:
    return ToolError(
        f"{tool}: output {path} already exists. Pass overwrite: true to replace it, or choose "
        "another output."
    )


def _land(tool: str, tmp: Path, path: Path, replace: bool) -> None:
    """Move ``tmp`` to ``path``; without ``replace`` an existing ``path`` is refused atomically."""
    if replace:
        os.replace(tmp, path)
        return
    try:
        os.link(tmp, path)
    except FileExistsError as exc:
        raise _exists(tool, path) from exc
    except OSError:
        # A file system without hard links: the check and the rename are no longer atomic.
        if path.exists():
            raise _exists(tool, path) from None
        os.replace(tmp, path)
        return
    tmp.unlink()


def atomic_write(tool: str, target: OutputPath, writer: Callable[[Path], None]) -> Path:
    """Write via a sibling temporary file with the same extension, then ``os.replace``."""
    path = target.path
    tmp = _temp_sibling(tool, path)
    try:
        writer(tmp)
        _refuse_if_canceled(tool)
        _land(tool, tmp, path, target.replace)
    except BaseException:
        tmp.unlink(missing_ok=True)
        target.release()
        raise
    return path


def atomic_write_many(
    tool: str,
    directory: Path,
    writers: Mapping[str, Callable[[Path], None]],
    *,
    overwrite: bool,
) -> list[Path]:
    """Write several files into ``directory`` all-or-nothing.

    Every file is written into a temporary directory first; only when all succeed are
    they renamed into place. Existing targets are refused unless ``overwrite``.
    """
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise _unwritable(tool, directory, exc) from exc
    targets = [directory / name for name in writers]
    clashes = [str(t) for t in targets if t.exists()]
    if clashes and not overwrite:
        raise ToolError(
            f"{tool}: {len(clashes)} output file(s) already exist ({', '.join(clashes[:3])}). "
            "Pass overwrite: true, or choose another 'prefix' or 'output_dir'."
        )
    try:
        staging = Path(tempfile.mkdtemp(prefix=".staging.", dir=directory))
    except OSError as exc:
        raise _unwritable(tool, directory, exc) from exc
    try:
        for name, writer in writers.items():
            writer(staging / name)
        _refuse_if_canceled(tool)
        landed: list[Path] = []
        try:
            for name in writers:
                _land(tool, staging / name, directory / name, overwrite)
                landed.append(directory / name)
        except BaseException:
            for path in landed:
                path.unlink(missing_ok=True)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return targets
