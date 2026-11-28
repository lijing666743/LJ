"""Run a legacy command with the experiment directories at their original paths."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess


DIRECTORIES = ("experiments", "dashboard_logs", "metadata")
WORKSPACE = Path(__file__).resolve().parents[2]


def checked_paths(workspace: Path) -> list[tuple[Path, Path]]:
    workspace = workspace.resolve(strict=True)
    storage = workspace / "logs" / ".repro"
    if storage.resolve(strict=True) != storage or not storage.is_dir():
        raise RuntimeError(f"Expected the local reproduction directory at {storage}")

    locations = [(storage / name, workspace / name) for name in DIRECTORIES]
    for stored, original in locations:
        if stored.resolve(strict=True) != stored or not stored.is_dir():
            raise RuntimeError(f"Expected the original directory at {stored}")
        if original.resolve() != original or original.exists() or original.is_symlink():
            raise FileExistsError(f"Original path is already in use: {original}")
    return locations


@contextmanager
def original_launch_configs(workspace: Path):
    """Use the flat, byte-identical launch profiles at their legacy paths."""
    logs = workspace / "logs"
    catalog = logs / "experiment_catalog.json"
    if not catalog.is_file():
        yield
        return
    aliases = json.loads(catalog.read_bytes()).get("deduplicated_launch_profiles", {})
    pending = []
    for original, record in aliases.items():
        relative, source = Path(original), Path(record["flat_path"])
        if (relative.is_absolute() or not relative.is_relative_to("experiments")
                or any(part in {"..", ".agents", "knowledge", ".git"} for part in relative.parts)
                or relative.suffix != ".json" or source.parent != Path("logs") or source.suffix != ".json"):
            raise RuntimeError(f"Invalid archived launch profile mapping: {original}")
        canonical, destination = workspace / source, workspace / relative
        if canonical.resolve(strict=True) != canonical or destination.resolve() != destination:
            raise RuntimeError(f"Unexpected link in launch profile mapping: {original}")
        content = canonical.read_bytes()
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise RuntimeError(f"Flat launch profile changed: {source}")
        if destination.exists():
            if destination.read_bytes() != content:
                raise RuntimeError(f"Existing launch profile differs from its verified copy: {original}")
        else:
            pending.append((destination, content))

    created = []
    created_directories = []
    try:
        for destination, content in pending:
            for parent in reversed(destination.parents):
                if parent.is_relative_to(workspace / "experiments") and not parent.exists():
                    parent.mkdir()
                    created_directories.append(parent)
            stream = destination.open("xb")
            try:
                with stream:
                    stream.write(content)
            except BaseException:
                destination.unlink()
                raise
            created.append((destination, content))
        yield
    finally:
        for destination, content in reversed(created):
            if (destination.resolve() == destination and destination.is_file()
                    and destination.read_bytes() == content):
                destination.unlink()
        for parent in reversed(created_directories):
            if parent.resolve() == parent and parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()


@contextmanager
def original_paths(workspace: Path):
    """Restore the historical layout for one command, then store it again."""
    workspace = workspace.resolve(strict=True)
    locations = checked_paths(workspace)
    lock = locations[0][0].parent / ".active"
    moved = []
    lock.touch(exist_ok=False)
    try:
        for stored, original in locations:
            stored.rename(original)
            moved.append((original, stored))
        with original_launch_configs(workspace):
            yield
    finally:
        for original, stored in reversed(moved):
            if original.resolve(strict=True) != original or stored.exists() or stored.is_symlink():
                raise RuntimeError(f"The command changed the directory layout: {original}")
            original.rename(stored)
        lock.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("pass the legacy command after --")
    try:
        with original_paths(WORKSPACE):
            return subprocess.run(command, cwd=WORKSPACE, check=False).returncode
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
