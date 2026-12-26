"""The code a training uses: which files, and where in them a setting is made.

Files are found where the engine's own Python finds them, and are only read, never imported. So
the same search works on the files on disk now and on the copy saved with an earlier run.
"""

import ast
import logging
import math
import operator
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path, PurePosixPath

from pydantic import BaseModel

from .config import EngineConfig

log = logging.getLogger(__name__)

SUFFIXES = {".py", ".toml", ".json", ".yaml", ".yml", ".xml", ".md", ".sh", ".lock"}
SKIPPED_FOLDERS = {"__pycache__", "logs", "outputs", "wandb", "node_modules", "build", "dist"}
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_EXCERPT_LINES = 120


class CodeRef(BaseModel):
    """A place in the code."""

    # Path in the saved copy, such as "microduck_hd1910_isaaclab/src/.../env_cfg.py".
    file: str
    # Where the file is (or was) on this PC.
    path: str
    line: int
    # True for your own project, False for the engine's code.
    own: bool
    text: str


class SettingRef(CodeRef):
    sets_weight: bool


@dataclass(frozen=True)
class CodeFile:
    name: str
    path: Path
    own: bool
    # Dotted Python name, or None for other files.
    module: str | None


def search_folders(config: EngineConfig) -> list[Path]:
    """Where the engine's Python looks for packages, without starting it."""
    folders = []
    for site in sorted((config.root / ".venv").glob("lib/python*/site-packages")):
        folders.append(site)
        for link in sorted(site.glob("*.pth")):
            for line in link.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("/") and Path(line).is_dir():
                    folders.append(Path(line))
    # Isaac Lab's own packages, however they were installed.
    folders += [path for path in sorted((config.root / "source").glob("*")) if path.is_dir()]
    return folders


def find_module(folders: list[Path], module: str) -> Path | None:
    """Folder of a package, or the file of a single module."""
    relative = Path(*module.split("."))
    for folder in folders:
        if (folder / relative / "__init__.py").is_file():
            return folder / relative
        if (folder / relative).with_suffix(".py").is_file():
            return (folder / relative).with_suffix(".py")
    # A package without an __init__.py.
    return next((folder / relative for folder in folders if (folder / relative).is_dir()), None)


def _walk(folder: Path) -> Iterator[Path]:
    for path in sorted(folder.iterdir()):
        if path.is_symlink() or path.name.startswith("."):
            continue
        if path.is_dir():
            if path.name not in SKIPPED_FOLDERS:
                yield from _walk(path)
        elif path.suffix in SUFFIXES and path.stat().st_size <= MAX_FILE_BYTES:
            yield path


def _module_name(path: PurePosixPath, start: str = "") -> str | None:
    if path.suffix != ".py":
        return None
    parts = [start] if start else []
    parts += path.with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def project_folder(package: Path) -> Path:
    """The project a package belongs to, or the package itself when it was installed as a copy."""
    if "site-packages" not in package.parts:
        for folder in list(package.parents)[:3]:
            if (folder / "pyproject.toml").is_file():
                return folder
    return package


def project_files(top: Path, project: str) -> Iterator[CodeFile]:
    """Every file of a task project; ``project`` is the name of its package."""
    package = find_module([top / "src", top, top.parent], project)
    for path in _walk(top):
        module = None
        if package and path.is_relative_to(package):
            module = _module_name(path.relative_to(package.parent))
        yield CodeFile(str(PurePosixPath(project, path.relative_to(top))), path, True, module)


def library_files(config: EngineConfig, first: tuple[Path, ...] = ()) -> Iterator[CodeFile]:
    folders = [*first, *search_folders(config)]
    for library in config.libraries:
        place = find_module(folders, library)
        if place is None:
            continue
        parent = library.rpartition(".")[0]
        for path in _walk(place) if place.is_dir() else [place]:
            relative = PurePosixPath(path.relative_to(place.parent))
            name = PurePosixPath(*parent.split("."), relative)
            yield CodeFile(str(name), path, False, _module_name(relative, parent))


def live_files(config: EngineConfig, first: tuple[Path, ...] = ()) -> list[CodeFile]:
    """The files on disk now. Packages that are not installed are left out."""
    found: dict[Path, CodeFile] = {}
    if package := find_module([*first, *search_folders(config)], config.project):
        for file in project_files(project_folder(package), config.project):
            found[file.path] = file
    for file in library_files(config, first):
        found.setdefault(file.path, file)
    return list(found.values())


@dataclass
class _Module:
    file: CodeFile
    text: str
    tree: ast.Module
    package: str
    definitions: dict[str, ast.stmt] = field(default_factory=dict)
    # Local name -> (module, name there).
    imports: dict[str, tuple[str, str]] = field(default_factory=dict)
    stars: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Registration:
    task: str
    module: _Module
    call: ast.Call
    # In a loop: what its names stand for in this round.
    loop: dict[str, ast.expr]


def _target_names(node: ast.stmt) -> list[str]:
    targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
    return [target.id for target in targets if isinstance(target, ast.Name)]


def _chain(node: ast.expr) -> list[str]:
    """``cfg.rewards["pose"].weight`` as ["cfg", "rewards", "pose", "weight"]."""
    parts: list[str] = []
    while True:
        if isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Subscript):
            # An index such as a loop variable can stand for any name.
            constant = isinstance(node.slice, ast.Constant)
            parts.append(str(node.slice.value) if constant else "*")
            node = node.value
        elif isinstance(node, ast.Name):
            return [node.id, *parts[::-1]]
        else:
            return []


def _aliases(node: ast.stmt) -> dict[str, list[str]]:
    """``terms = cfg.observations["critic"].terms`` in a function: what ``terms`` stands for."""
    found = {}
    if isinstance(node, ast.FunctionDef):
        for item in ast.walk(node):
            if isinstance(item, ast.Assign) and len(chain := _chain(item.value)) > 1:
                found |= dict.fromkeys(_target_names(item), chain)
    return found


def _named_by_code(node: ast.stmt, section: str, term: str) -> list[ast.AST]:
    """Where a term is set whose name is put together while the code runs:
    ``cfg.rewards[name] = ...`` in a loop over a list, or ``cfg.rewards[f"{name}_rate"] = ...``."""
    found = []
    for item in ast.walk(node):
        if not isinstance(item, ast.Assign) or not isinstance(item.targets[0], ast.Subscript):
            continue
        target = item.targets[0]
        if _chain(target.value)[-1:] != [section]:
            continue
        if isinstance(target.slice, ast.JoinedStr):
            parts = [
                re.escape(str(part.value)) if isinstance(part, ast.Constant) else ".+"
                for part in target.slice.values
            ]
            if any(part != ".+" for part in parts) and re.fullmatch("".join(parts), term):
                found.append(item)
        elif isinstance(target.slice, ast.Name):
            # The list says the values of each term, so its entry is the place to change.
            found += [
                entry
                for entry in ast.walk(node)
                if isinstance(entry, ast.Tuple)
                and any(isinstance(e, ast.Constant) and e.value == term for e in entry.elts)
            ]
    return found


def _names(node: ast.AST) -> list[str]:
    return [child.id for child in ast.walk(node) if isinstance(child, ast.Name)]


def _sets_weight(node: ast.AST) -> bool:
    return any(isinstance(n, ast.keyword) and n.arg == "weight" for n in ast.walk(node))


def _is_negative(node: ast.expr, assigned: dict[str, list[ast.expr]], depth: int = 0) -> bool:
    if depth > 6:
        return False
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return not _is_negative(node.operand, assigned, depth + 1)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        sides = (node.left, node.right)
        return sum(_is_negative(side, assigned, depth + 1) for side in sides) == 1
    if isinstance(node, ast.Name):
        # The first value gives the sign; later ones such as "out = out * gate" keep it.
        first = min(assigned.get(node.id, []), key=lambda value: value.lineno, default=None)
        return first is not None and _is_negative(first, assigned, depth + 1)
    return False


class CodeIndex:
    """Finds functions and settings in a set of files."""

    def __init__(self, files: list[CodeFile], texts: dict[str, str]):
        self.all_files = files
        self._files = [file for file in files if file.module and file.name in texts]
        self._texts = texts

    @cached_property
    def _modules(self) -> dict[str, _Module]:
        modules = {}
        for file in self._files:
            text = self._texts[file.name]
            try:
                tree = ast.parse(text)
            except (SyntaxError, ValueError):
                log.warning("Cannot read %s", file.path)
                continue
            is_package = file.path.name == "__init__.py"
            package = file.module if is_package else file.module.rpartition(".")[0]
            module = _Module(file, text, tree, package)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self._add_import(module, node)
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    module.definitions[node.name] = node
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    for name in _target_names(node):
                        module.definitions[name] = node
            modules[file.module] = module
        return modules

    @staticmethod
    def _add_import(module: _Module, node: ast.ImportFrom) -> None:
        source = node.module or ""
        if node.level:
            parts = module.package.split(".")
            base = parts[: len(parts) - node.level + 1]
            source = ".".join([*base, *([source] if source else [])])
        for alias in node.names:
            if alias.name == "*":
                module.stars.append(source)
            else:
                module.imports[alias.asname or alias.name] = (source, alias.name)

    def _find(self, module: str, name: str, depth: int = 0) -> tuple[_Module, ast.stmt] | None:
        """Definition of ``name`` as seen from ``module``, through imports."""
        here = self._modules.get(module)
        if here is None or depth > 8:
            return None
        if name in here.definitions:
            return here, here.definitions[name]
        if name in here.imports:
            return self._find(*here.imports[name], depth + 1)
        for source in here.stars:
            if found := self._find(source, name, depth + 1):
                return found
        return None

    def _mentioned(self, module: _Module, node: ast.AST) -> Iterator[tuple[_Module, ast.stmt]]:
        """What a piece of code names: anything by its own name, and classes as ``module.Class``."""
        for item in ast.walk(node):
            if isinstance(item, ast.Name):
                if found := self._find(module.file.module, item.id):
                    yield found
            elif isinstance(item, ast.Attribute) and isinstance(item.value, ast.Name):
                source = module.imports.get(item.value.id)
                found = self._find(".".join(source), item.attr) if source else None
                if found and isinstance(found[1], ast.ClassDef):
                    yield found

    def _ref(self, module: _Module, node: ast.AST) -> dict:
        lines = module.text.splitlines()
        decorators = getattr(node, "decorator_list", [])
        first = min([node.lineno, *(d.lineno for d in decorators)])
        last = min(node.end_lineno, first + MAX_EXCERPT_LINES - 1)
        text = lines[first - 1 : last]
        if last < node.end_lineno:
            text.append("...")
        indent = min((len(t) - len(t.lstrip()) for t in text if t.strip()), default=0)
        return {
            "file": module.file.name,
            "path": str(module.file.path),
            "line": node.lineno,
            "own": module.file.own,
            "text": "\n".join(line[indent:] for line in text),
        }

    def function(self, dotted: str) -> CodeRef | None:
        """``package.module:name`` or ``package.module.name``."""
        module, _, name = dotted.replace(":", ".").rpartition(".")
        found = self._find(module, name)
        return CodeRef(**self._ref(*found)) if found else None

    def returns_negative(self, dotted: str) -> bool:
        """True when the code plainly returns minus something, so a positive weight takes away."""
        module, _, name = dotted.replace(":", ".").rpartition(".")
        found = self._find(module, name)
        node = found[1] if found else None
        if isinstance(node, ast.ClassDef):
            methods = [item for item in node.body if isinstance(item, ast.FunctionDef)]
            node = next((item for item in methods if item.name == "__call__"), None)
        if not isinstance(node, ast.FunctionDef):
            return False
        assigned: dict[str, list[ast.expr]] = {}
        for item in ast.walk(node):
            if isinstance(item, ast.Assign):
                for target in _target_names(item):
                    assigned.setdefault(target, []).append(item.value)
        returns = [r.value for r in ast.walk(node) if isinstance(r, ast.Return) and r.value]
        return bool(returns) and all(_is_negative(value, assigned) for value in returns)

    # Settings ---------------------------------------------------------------------------------

    @cached_property
    def registrations(self) -> list["Registration"]:
        """Every task that the code registers, also those registered in a loop over a list."""
        found = []
        for module in self._modules.values():
            for statement in module.tree.body:
                found += self._registered(module, statement, {})
        return found

    def _registered(
        self, module: _Module, node: ast.AST, loop: dict[str, ast.expr]
    ) -> Iterator["Registration"]:
        if isinstance(node, ast.For):
            for names in self._rounds(module, node):
                for child in node.body:
                    yield from self._registered(module, child, loop | names)
            return
        if isinstance(node, ast.Call) and "register" in (_chain(node.func) or [""])[-1]:
            named = {keyword.arg: keyword.value for keyword in node.keywords}
            name = named.get("task_id") or named.get("id") or next(iter(node.args), None)
            if name is not None and (task := self._text(module, name, loop)):
                yield Registration(task, module, node, loop)
            return
        for child in ast.iter_child_nodes(node):
            yield from self._registered(module, child, loop)

    def _rounds(self, module: _Module, node: ast.For) -> Iterator[dict[str, ast.expr]]:
        """What the names of a loop stand for in each round. Nothing for a list made by code."""
        items = node.iter
        if isinstance(items, ast.Name):
            items = getattr(module.definitions.get(items.id), "value", None)
        if not isinstance(items, (ast.Tuple, ast.List)):
            return
        for item in items.elts:
            if isinstance(node.target, ast.Name):
                yield {node.target.id: item}
            elif isinstance(node.target, ast.Tuple) and isinstance(item, (ast.Tuple, ast.List)):
                pairs = zip(node.target.elts, item.elts, strict=False)
                yield {name.id: value for name, value in pairs if isinstance(name, ast.Name)}

    def _text(self, module: _Module, node: ast.expr | None, loop: dict[str, ast.expr]) -> str:
        """A string that the code writes down or puts together. Empty when it is not known."""
        if isinstance(node, ast.Constant):
            return str(node.value)
        if isinstance(node, ast.JoinedStr):
            parts = [self._text(module, part, loop) for part in node.values]
            return "".join(parts) if all(parts) else ""
        if isinstance(node, ast.FormattedValue):
            return self._text(module, node.value, loop)
        if isinstance(node, ast.Name):
            if node.id in loop:
                return self._text(module, loop[node.id], {})
            value = getattr(module.definitions.get(node.id), "value", None)
            return self._text(module, value, {}) if isinstance(value, ast.Constant) else ""
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "lower":
            return self._text(module, node.func.value, loop).lower()
        return ""

    def _entry_points(self, registration: "Registration") -> list[tuple[_Module, ast.stmt]]:
        module, call, loop = registration.module, registration.call, registration.loop
        found = []
        for name in _names(call):
            for inner in _names(loop[name]) if name in loop else [name]:
                found.append(self._find(module.file.module, inner))
        for node in ast.walk(call):  # "package.module:Class", also as f"{_CFG}:Class"
            if isinstance(node, (ast.Constant, ast.JoinedStr)):
                text = self._text(module, node, loop)
                if text.count(":") == 1:
                    found.append(self._find(*text.split(":")))
        return [item for item in found if item]

    def experiment(self, registration: "Registration") -> str | None:
        """Name of the folder that this task's runs go to."""
        module, call = registration.module, registration.call
        places = [(module, call, registration.loop)]
        places += [(m, node, {}) for m, node in self._entry_points(registration)]
        for where, node, loop in places:
            for item in ast.walk(node):
                if not isinstance(item, ast.keyword) or item.arg != "experiment_name":
                    continue
                if name := self._text(where, item.value, loop):
                    return name
        return None

    def _reach(self, starts: list[tuple[_Module, ast.stmt]]) -> list[tuple[_Module, ast.stmt]]:
        """Everything the starting points are built from, nearest first."""
        seen: dict[int, tuple[_Module, ast.stmt]] = {}
        queue = list(starts)
        while queue:
            module, node = queue.pop(0)
            if id(node) in seen:
                continue
            seen[id(node)] = (module, node)
            queue += self._mentioned(module, node)
        return list(seen.values())

    def _bases(self, module: _Module, node: ast.stmt) -> list[tuple[_Module, ast.stmt]]:
        """A class and the classes it inherits from."""
        result, queue = [], [(module, node)]
        while queue:
            item = queue.pop(0)
            if not isinstance(item[1], ast.ClassDef) or item in result:
                continue
            result.append(item)
            for base in item[1].bases:
                if found := self._nested_class(item[0], base):
                    queue.append(found)
                queue += self._mentioned(item[0], base)
        return result

    def _nested_class(self, module: _Module, node: ast.expr) -> tuple[_Module, ast.stmt] | None:
        """``module.Outer.Inner`` or ``Outer.Inner``."""
        if not isinstance(node, ast.Attribute):
            return None
        for owner, outer in self._mentioned(module, node.value):
            if isinstance(outer, ast.ClassDef):
                for item in outer.body:
                    if isinstance(item, ast.ClassDef) and item.name == node.attr:
                        return owner, item
        return None

    def task(self, task: str) -> "TaskCode":
        registration = next((item for item in self.registrations if item.task == task), None)
        reached = self._reach(self._entry_points(registration)) if registration else []
        return TaskCode(self, reached)


class TaskCode:
    """The part of the code that makes up one task's settings."""

    def __init__(self, index: CodeIndex, reached: list[tuple[_Module, ast.stmt]]):
        self._index = index
        self._reached = reached

    def _section_classes(self, section: str) -> list[tuple[_Module, ast.stmt]]:
        """Isaac Lab: the classes behind ``rewards: X = X()``, most specific first."""
        result = []
        for module, node in self._reached:
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if isinstance(item, (ast.Assign, ast.AnnAssign)) and section in _target_names(item):
                    for found in self._index._mentioned(module, item):
                        result += [x for x in self._index._bases(*found) if x not in result]
        return result

    def _group_classes(self, section: str, group: str) -> list[tuple[_Module, ast.stmt]]:
        """Isaac Lab: the classes behind ``policy: PolicyCfg = PolicyCfg()`` inside a section."""
        classes = self._section_classes(section)
        inner = {
            item.name: (module, item)
            for module, node in reversed(classes)
            for item in node.body
            if isinstance(item, ast.ClassDef)
        }
        result = []
        for module, node in classes:
            for item in node.body:
                if isinstance(item, (ast.Assign, ast.AnnAssign)) and group in _target_names(item):
                    for name in _names(item):
                        found = inner.get(name) or self._index._find(module.file.module, name)
                        if found:
                            result += [x for x in self._index._bases(*found) if x not in result]
        return result

    @staticmethod
    def _group_dict(node: ast.stmt, group: str, term: str) -> list[tuple[ast.AST, bool]]:
        """mjlab: the entry in ``actor_terms = {...}``, also through ``**actor_terms``."""
        dicts = {
            name: item.value
            for item in ast.walk(node)
            if isinstance(item, ast.Assign) and isinstance(item.value, ast.Dict)
            for name in _target_names(item)
        }
        queue, seen = [f"{group}_terms"], set()
        while queue:
            name = queue.pop(0)
            if name in seen or name not in dicts:
                continue
            seen.add(name)
            if entries := TaskCode._entries(dicts[name], term):
                return entries
            for key, value in zip(dicts[name].keys, dicts[name].values, strict=True):
                if key is None and isinstance(value, ast.Name):
                    queue.append(value.id)
        return []

    def settings(self, section: str, term: str, group: str | None = None) -> list[SettingRef]:
        """Where a term is set. The first one that sets a value is the one that counts."""
        found: list[tuple[_Module, ast.AST, bool]] = []
        for module, node in self._reached:
            here = []
            aliases = _aliases(node)
            for item in ast.walk(node):
                here += self._assignments(item, section, term, group, aliases)
            if group:
                here += self._group_dict(node, group, term)
            # Of statements in one function, the last one counts.
            here.sort(key=lambda pair: -pair[0].lineno)
            found += [(module, item, weight) for item, weight in here]
        classes = self._group_classes(section, group) if group else self._section_classes(section)
        for module, node in classes:
            for item in node.body:
                if isinstance(item, (ast.Assign, ast.AnnAssign)) and term in _target_names(item):
                    found.append((module, item, _sets_weight(item)))
        if not found and not group:
            found = [
                (module, item, _sets_weight(item))
                for module, node in self._reached
                for item in _named_by_code(node, section, term)
            ]
        refs, seen = [], set()
        for module, item, weight in found:
            ref = SettingRef(**self._index._ref(module, item), sets_weight=weight)
            if (ref.file, ref.line) not in seen:
                seen.add((ref.file, ref.line))
                refs.append(ref)
        return refs

    @staticmethod
    def _assignments(
        node: ast.AST,
        section: str,
        term: str,
        group: str | None,
        aliases: dict[str, list[str]],
    ) -> list[tuple[ast.AST, bool]]:
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                chain = _chain(target)
                if len(chain) > 1:
                    chain = [*aliases.get(chain[0], chain[:1]), *chain[1:]]
                if group:
                    # observations["actor"].terms["imu"] or observations.policy.imu
                    chain = [part for part in chain if part != "terms"]
                    if section in chain and chain[chain.index(section) + 1 :][:1] in (
                        [group],
                        ["*"],
                    ):
                        del chain[chain.index(section) + 1]
                    else:
                        continue
                for i in range(len(chain) - 1):
                    if chain[i : i + 2] == [section, term]:
                        rest = chain[i + 2 :]
                        return [(node, rest == ["weight"] if rest else _sets_weight(node.value))]
                if chain and chain[-1] == section and isinstance(node.value, ast.Dict):
                    return TaskCode._entries(node.value, term)
        if (
            isinstance(node, ast.keyword)
            and node.arg == section
            and isinstance(node.value, ast.Dict)
        ):
            return TaskCode._entries(node.value, term)
        return []

    @staticmethod
    def _entries(node: ast.Dict, term: str) -> list[tuple[ast.AST, bool]]:
        for key, value in zip(node.keys, node.values, strict=True):
            if isinstance(key, ast.Constant) and key.value == term:
                entry = ast.copy_location(ast.Expr(value), key)
                entry.end_lineno, entry.end_col_offset = value.end_lineno, value.end_col_offset
                return [(entry, _sets_weight(value))]
        return []

    def override(self, section: str) -> CodeRef | None:
        """Your own place for changes to a section: its class, or else the task's settings."""
        own = [item for item in self._section_classes(section) if item[0].file.own]
        own += [
            (module, node)
            for module, node in self._reached
            if module.file.own and re.search("env_?cfg", getattr(node, "name", ""), re.IGNORECASE)
        ]
        for module, node in own:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                return CodeRef(**self._index._ref(module, node))
        return None

    # Single values ----------------------------------------------------------------------------

    def place(self, name: str, value: object) -> CodeRef | None:
        """Where ``name`` gets this value. A named constant counts as the place, because that is
        where you change it. None when no statement gives exactly this value, which is so for the
        framework's own defaults."""
        found: list[tuple[bool, CodeRef]] = []
        for module, node in self._reached:
            for expression, at in _given(node, name):
                known, result, origin = self._value(module, expression, node)
                if known and _equal(result, value):
                    ref = CodeRef(**self._index._ref(*(origin or (module, at))))
                    found.append((ref.own, ref))
        # Your own project overrides the framework.
        return next((ref for own, ref in found if own), found[0][1] if found else None)

    def definition(self, part: str) -> CodeRef | None:
        """A function of your own project that this task calls, by a part of its name."""
        for module, node in self._reached:
            for item in ast.walk(node):
                if isinstance(item, ast.Name) and part in item.id:
                    found = self._index._find(module.file.module, item.id)
                elif isinstance(item, ast.Attribute) and part in item.attr:
                    found = self._attribute(module, item)
                else:
                    continue
                if found and found[0].file.own and isinstance(found[1], ast.FunctionDef):
                    return CodeRef(**self._index._ref(*found))
        return None

    def _attribute(self, module: _Module, node: ast.Attribute) -> tuple[_Module, ast.stmt] | None:
        """``c.VIN`` after ``from . import constants as c``."""
        if not isinstance(node.value, ast.Name):
            return None
        source, name = module.imports.get(node.value.id, ("", ""))
        return self._index._find(f"{source}.{name}", node.attr)

    def file(self, path: str) -> CodeRef | None:
        """A file that is not Python, such as a list of parameters."""
        for file in self._index.all_files:
            if str(file.path) == path:
                return CodeRef(file=file.name, path=path, line=1, own=file.own, text="")
        return None

    def _value(
        self, module: _Module, node: ast.expr, scope: ast.stmt, depth: int = 0
    ) -> tuple[bool, object, tuple[_Module, ast.stmt] | None]:
        """(known, value, the constant it was read from) of a simple expression."""
        unknown = (False, None, None)
        if depth > 6:
            return unknown

        def inner(part: ast.expr):
            return self._value(module, part, scope, depth + 1)

        if isinstance(node, ast.Constant):
            return True, node.value, None
        if isinstance(node, (ast.Tuple, ast.List)):
            parts = [inner(item) for item in node.elts]
            return all(p[0] for p in parts), [p[1] for p in parts], None
        if isinstance(node, ast.Dict):
            keys = [inner(key) if key else unknown for key in node.keys]
            values = [inner(item) for item in node.values]
            if not all(part[0] for part in [*keys, *values]):
                return unknown
            return True, {k[1]: v[1] for k, v in zip(keys, values, strict=True)}, None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            known, value, origin = inner(node.operand)
            return (True, -value, origin) if known and _is_number(value) else unknown
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
            left, right = inner(node.left), inner(node.right)
            if left[0] and right[0] and _is_number(left[1]) and _is_number(right[1]):
                try:
                    return True, _OPERATIONS[type(node.op)](left[1], right[1]), None
                except (ZeroDivisionError, OverflowError):
                    return unknown
            return unknown
        if isinstance(node, ast.Subscript):
            known, value, origin = inner(node.value)
            key = inner(node.slice)
            try:
                return (True, value[key[1]], origin) if known and key[0] else unknown
            except (IndexError, KeyError, TypeError):
                return unknown
        if isinstance(node, ast.Name):
            if isinstance(scope, ast.FunctionDef) and depth == 0:
                position = _parameter(scope, node.id)
                if position is not None:
                    return self._argument(module, scope, node.id, position)
            found = self._index._find(module.file.module, node.id)
        elif isinstance(node, ast.Attribute):
            found = self._attribute(module, node)
        else:
            return unknown
        expression = getattr(found[1], "value", None) if found else None
        if not isinstance(expression, ast.expr):
            return unknown
        known, value, _ = self._value(found[0], expression, found[1], depth + 1)
        return known, value, found

    def _argument(self, module: _Module, function: ast.FunctionDef, name: str, position: int):
        """The value a parameter gets where this task calls the function, or else its default."""
        for caller, node in self._reached:
            for call in ast.walk(node):
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                    continue
                target = self._index._find(caller.file.module, call.func.id)
                if target is None or target[1] is not function:
                    continue
                given = next((k.value for k in call.keywords if k.arg == name), None)
                if given is None and position < len(call.args):
                    given = call.args[position]
                if given is not None:
                    return self._value(caller, given, node, 1)
        defaults = function.args.defaults
        first = len(function.args.args) - len(defaults)
        if position >= first:
            return self._value(module, defaults[position - first], function, 1)
        return False, None, None


_OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parameter(function: ast.FunctionDef, name: str) -> int | None:
    names = [argument.arg for argument in function.args.args]
    return names.index(name) if name in names else None


def _given(node: ast.stmt, name: str) -> Iterator[tuple[ast.expr, ast.AST]]:
    """Expressions that a statement gives to ``name``, with the line to show; the last one in a
    statement counts, so it comes first."""
    found = []
    for item in ast.walk(node):
        if isinstance(item, ast.keyword) and item.arg == name:
            found.append((item.value, item))
        elif isinstance(item, (ast.Assign, ast.AnnAssign)) and item.value is not None:
            targets = item.targets if isinstance(item, ast.Assign) else [item.target]
            for target in targets:
                if (_chain(target) or [None])[-1] == name:
                    found.append((item.value, item))
        elif isinstance(item, ast.Dict):
            for key, value in zip(item.keys, item.values, strict=True):
                if isinstance(key, ast.Constant) and key.value == name:
                    found.append((value, value))
    yield from sorted(found, key=lambda pair: -pair[1].lineno)


def _equal(found: object, value: object) -> bool:
    if isinstance(found, (list, tuple)) and isinstance(value, (list, tuple)):
        return len(found) == len(value) and all(map(_equal, found, value))
    if isinstance(found, dict) and isinstance(value, dict):
        return found.keys() == value.keys() and all(_equal(found[k], value[k]) for k in found)
    if _is_number(found) and _is_number(value):
        return math.isclose(found, value, rel_tol=1e-9)
    return type(found) is type(value) and found == value
