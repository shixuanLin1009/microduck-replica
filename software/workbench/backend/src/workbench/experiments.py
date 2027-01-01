"""Experiments: folders that keep the runs which answer one question, with notes and videos.

They are next to the folders that Isaac Lab makes for each task, and are told apart by their
README. ``_template``, when there is one, is copied for a new experiment.
"""

import re
import shutil
from pathlib import Path

from pydantic import BaseModel

README = "README.md"
TEMPLATE = "_template"
NOTES = "# {name}\n\n- Question:\n\n## Result\n\n## Conclusion and next step\n"


class Experiment(BaseModel):
    name: str
    # The first heading of its README.
    title: str
    runs: int


class Experiments:
    def __init__(self, root: Path):
        self._root = root

    def views(self) -> list[Experiment]:
        """Names start with a date, so the newest comes first."""
        found = []
        for readme in self._root.glob(f"*/{README}"):
            folder = readme.parent
            if folder.name.startswith(("_", ".")):
                continue
            text = readme.read_text(encoding="utf-8", errors="replace")
            heading = re.search(r"^# +(.+?)\s*$", text, re.MULTILINE)
            found.append(
                Experiment(
                    name=folder.name,
                    title=heading[1] if heading else folder.name,
                    runs=sum(1 for _ in folder.glob("*/params")),
                )
            )
        return sorted(found, key=lambda experiment: experiment.name, reverse=True)

    def prepare(self, name: str) -> None:
        """Make the folder of a new experiment. One that exists is left as it is."""
        folder = self._root / name
        if folder.exists():
            return
        template = self._root / TEMPLATE
        if template.is_dir():
            shutil.copytree(template, folder)
        folder.mkdir(parents=True, exist_ok=True)
        readme = folder / README
        text = readme.read_text(encoding="utf-8") if readme.is_file() else NOTES
        text = text.replace("# Title\n", "# {name}\n", 1).replace("{name}", name, 1)
        readme.write_text(text, encoding="utf-8")
