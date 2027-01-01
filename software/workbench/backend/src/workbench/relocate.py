"""Moves older data to where the workbench looks for it now. Run it once, with the workbench
stopped and nothing training:

    uv run python -m workbench.relocate [--experiments FOLDER] [--apply]

Test results and saved code go from the state folder into the folder of their run. With
``--experiments``, all runs are then copied there (Isaac Lab's as they are, mjlab's below
``_mjlab``), and ``logs/rsl_rl`` of each engine becomes a link to the copy. Nothing is deleted:
the originals stay in ``logs/rsl_rl.before-move`` and ``moved-into-runs``. Without ``--apply`` it
only says what it would do.
"""

import argparse
import os
import shutil
from pathlib import Path

from .config import Config, load_config
from .engines import ENGINE_LABELS, engine_config
from .origins import CHECKOUT_NOTE
from .runs import CODE, EVALUATION, RunLibrary

MJLAB = "_mjlab"
OLD_LOGS = "rsl_rl.before-move"
OLD_STATE = "moved-into-runs"


class RelocateError(Exception):
    pass


def _sizes(folder: Path) -> dict[str, int]:
    return {
        str(path.relative_to(folder)): path.stat().st_size
        for path in folder.rglob("*")
        if path.is_file()
    }


def _copy(source: Path, target: Path) -> None:
    """Appears under its name only when it is complete."""
    partial = target.with_name(f".{target.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(source, partial)
    if _sizes(source) != _sizes(partial):
        raise RelocateError(f"The copy of {source} is not complete. Nothing was switched.")
    partial.rename(target)


def move_state(config: Config, apply: bool) -> list[str]:
    runs, state, done = RunLibrary(config), config.server.state_dir, []
    for old, new in (("scores", EVALUATION), ("snapshots", CODE)):
        for folder in sorted((state / old).glob("*~*~*")):
            try:
                target = runs.path(folder.name) / new
            except KeyError:
                done.append(f"left: {folder} (its run is gone)")
                continue
            if target.exists():
                done.append(f"left: {folder} ({target} exists)")
                continue
            done.append(f"{folder} -> {target}")
            if apply:
                _copy(folder, target)
                kept = state / OLD_STATE / old
                kept.mkdir(parents=True, exist_ok=True)
                folder.rename(kept / folder.name)
    return done


def move_runs(config: Config, experiments: Path, apply: bool) -> list[str]:
    done, plans = [], []
    for engine in ENGINE_LABELS:
        logs = engine_config(config, engine).log_root
        top = experiments / MJLAB if engine == "mjlab" else experiments
        if logs.is_symlink() or not logs.is_dir():
            done.append(f"left: {logs} (a link already, or missing)")
            continue
        folders = []
        for path in sorted(logs.iterdir()):
            if path.is_symlink() and not path.exists():
                done.append(f"left: {path} (a link to a folder that is gone)")
            elif path.is_symlink() and path.resolve().parent == top:
                done.append(f"left: {path} (its runs are already there)")
            elif path.is_dir():
                folders.append(path)
        if taken := [path.name for path in folders if (top / path.name).exists()]:
            raise RelocateError(f"Already in {top}: {', '.join(taken)}")
        plans.append((engine, logs, top, folders))
    for engine, logs, top, folders in plans:
        for folder in folders:
            done.append(f"{folder} -> {top / folder.name}")
            if not apply:
                continue
            top.mkdir(parents=True, exist_ok=True)
            _copy(folder, top / folder.name)
            if engine == "mjlab":
                # Until now the place of a run told which checkout it was trained from.
                checkout = folder.resolve().parents[2]
                for params in (top / folder.name).glob("*/params"):
                    (params.parent / CHECKOUT_NOTE).write_text(f"{checkout}\n", encoding="utf-8")
    for _engine, logs, top, _folders in plans:
        done.append(f"{logs} becomes a link to {top}")
        if apply:
            top.mkdir(parents=True, exist_ok=True)
            logs.rename(logs.with_name(OLD_LOGS))
            os.symlink(top, logs)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--experiments", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        target = args.experiments and args.experiments.expanduser().resolve()
        if target:
            move_runs(config, target, apply=False)  # finds conflicts before anything is moved
        done = move_state(config, args.apply)
        if target:
            done += move_runs(config, target, args.apply)
    except RelocateError as error:
        raise SystemExit(str(error)) from None
    print("\n".join(done) or "Nothing to do.")
    if not args.apply:
        print("Nothing was changed. Add --apply to do it.")


if __name__ == "__main__":
    main()
