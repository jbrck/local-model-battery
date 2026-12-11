"""Prerequisite resolution: which legs can run here, and what is missing when they cannot.

A missing dependency is a skipped leg with a reason, never a crash and never a silent zero.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from scripts.lib.config import get_dotted, resolve_optional_path, sha256_prefix
from scripts.lib.env_probe import HostFacts
from scripts.lib.legs import Interpreter, Leg, interpreter_hint, resolve_interpreter
from scripts.lib.server_probe import ServerFacts

NLTK_DATA_DIRS = ("NLTK_DATA",)
# The interpreter that carries ifbench and nltk. The planner's check and the leg's
# --ifbench-python default both read it, so the plan and the run cannot disagree.
IFBENCH_PYTHON_ENV = "IFBENCH_PYTHON"
NLTK_PROBE = "import importlib.util, sys\nsys.exit(0 if importlib.util.find_spec('nltk') else 3)"
NLTK_SUBDIR = "tokenizers/punkt"
# Ask the target interpreter, not this one, whether the leg's helpers are importable.
IMPORT_PROBE = "import importlib, sys\nfor name in sys.argv[1:]: importlib.import_module(name)"
IMPORT_TIMEOUT_S = 120


@dataclass(frozen=True)
class Dependency:
    """One prerequisite: present, or absent with the reason."""

    name: str
    available: bool
    detail: str

    def to_dict(self) -> dict:
        return {"name": self.name, "available": self.available, "detail": self.detail}


@dataclass(frozen=True)
class Judge:
    """The scoring model for the writing suite. It must not be the model under test.

    `pinned` is true when the standard supplied the model rather than the operator,
    which is what makes two runs' writing scores comparable.
    """

    model: str | None = None
    endpoint: str | None = None
    under_test: str | None = None
    pinned: bool = False

    @property
    def configured(self) -> bool:
        return bool(self.model and self.endpoint)

    @property
    def is_self_judging(self) -> bool:
        return bool(self.model and self.under_test and self.model == self.under_test)


def _external_entry(standard: dict, entry_id: str) -> dict:
    for entry in get_dotted(standard, "data.external", []) or []:
        if entry.get("id") == entry_id:
            return entry
    return {}


def _tool_dependency(host: HostFacts, name: str) -> Dependency:
    fact = host.tool(name)
    if fact and fact.available:
        return Dependency(name, True, f"{fact.path} ({fact.version or 'version unknown'})")
    return Dependency(name, False, f"{name} is not on PATH")


def _entry_shape_problem(entry_id: str, resolved: Path, want_file: bool) -> Dependency | None:
    """A path of the wrong kind: a directory where the data file belongs, or the reverse."""
    if want_file and not resolved.is_file():
        return Dependency(entry_id, False, f"{resolved} is not a file")
    if not want_file and not resolved.is_dir():
        return Dependency(entry_id, False, f"{resolved} is not a directory")
    return None


def _entry_hash_problem(entry_id: str, resolved: Path, entry: dict) -> Dependency | None:
    """A file whose first 16 hash digits do not match the pin in the standard."""
    pinned = str(entry.get("sha256_16") or "")
    if pinned and resolved.is_file():
        actual = sha256_prefix(resolved)
        if actual != pinned:
            return Dependency(entry_id, False,
                              f"hash mismatch at {resolved}: {actual} != {pinned}")
    return None


def _path_dependency(standard: dict, entry_id: str, want_file: bool) -> Dependency:
    """Check an external data path, and its hash when the manifest pins one."""
    entry = _external_entry(standard, entry_id)
    if not entry:
        return Dependency(entry_id, False, f"{entry_id} is not declared in standard.toml")
    resolved = resolve_optional_path(str(entry.get("path") or ""),
                                     entry.get("path_env") or None)
    if resolved is None:
        hint = entry.get("fetch") or "see standard.toml"
        return Dependency(entry_id, False, f"not found at {entry.get('path')!r}; fetch: {hint}")
    problem = _entry_shape_problem(entry_id, resolved, want_file)
    if problem is None:
        problem = _entry_hash_problem(entry_id, resolved, entry)
    if problem is not None:
        return problem
    return Dependency(entry_id, True, str(resolved))


def _nltk_importable(python: str) -> tuple[bool, str]:
    """Whether `python` can import nltk, and a reason when it cannot."""
    if python == sys.executable:
        found = importlib.util.find_spec("nltk") is not None
        return found, "" if found else "the nltk module is not installed"
    if not Path(python).exists():
        return False, f"{IFBENCH_PYTHON_ENV} {python!r} does not exist"
    try:
        result = subprocess.run([python, "-c", NLTK_PROBE], capture_output=True,
                                timeout=IMPORT_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{python} could not be asked about nltk: {exc}"
    if result.returncode == 0:
        return True, ""
    return False, f"the nltk module is not installed under {python} ({IFBENCH_PYTHON_ENV})"


def _nltk_dependency() -> Dependency:
    """The corpus check, run against the interpreter that will verify IFBench.

    That is IFBENCH_PYTHON when set, and this interpreter otherwise. Asking the wrong one
    reports "nltk is not installed" on a host whose benchmark venv has it.
    """
    python = os.environ.get(IFBENCH_PYTHON_ENV) or sys.executable
    importable, reason = _nltk_importable(python)
    if not importable:
        return Dependency("nltk_data", False, reason)
    for env_name in NLTK_DATA_DIRS:
        root = os.environ.get(env_name)
        if root and (Path(root) / NLTK_SUBDIR).exists():
            return Dependency("nltk_data", True, f"{root}/{NLTK_SUBDIR}")
    return Dependency("nltk_data", False,
                      "nltk is installed but no punkt corpus is on NLTK_DATA")


def resolve_dependency(name: str, standard: dict, host: HostFacts,
                       judge: Judge | None = None) -> Dependency:
    """Resolve one prerequisite by name. Unknown names are reported, not ignored."""
    if name == "docker_sandbox":
        return _tool_dependency(host, "docker")
    if name == "benchlocal_cli":
        return _tool_dependency(host, "benchlocal-cli")
    if name == "tool_eval_bench":
        return _tool_dependency(host, "tool-eval-bench")
    if name == "lcb_source":
        return _path_dependency(standard, "lcb_source", want_file=False)
    if name == "lcb_data":
        return _path_dependency(standard, "lcb_data", want_file=True)
    if name == "nltk_data":
        return _nltk_dependency()
    if name == "judge_endpoint":
        return _judge_dependency(judge)
    return Dependency(name, False, f"{name} has no check implemented")


def _judge_dependency(judge: Judge | None) -> Dependency:
    if judge is None or not judge.configured:
        return Dependency("judge_endpoint", False,
                          "no judge model configured, so the writing suite can generate but "
                          "cannot be scored")
    if judge.is_self_judging:
        return Dependency("judge_endpoint", False,
                          f"the judge is the model under test ({judge.model})")
    return Dependency("judge_endpoint", True, f"{judge.model} at {judge.endpoint}")


def resolve_prereqs(leg: Leg, standard: dict, host: HostFacts,
                    judge: Judge | None = None) -> tuple[Dependency, ...]:
    """Every prerequisite this leg declares, resolved.

    The interpreter check is the one that needs the leg itself, since the path it inspects is
    resolved from the leg's own environment variable.
    """
    resolved = []
    for name in leg.prereqs:
        if name == "interpreter_imports":
            resolved.append(interpreter_dependency(leg, standard))
        else:
            resolved.append(resolve_dependency(name, standard, host, judge))
    return tuple(resolved)


def interpreter_dependency(leg: Leg, standard: dict) -> Dependency:
    """Whether the leg's interpreter can import what the leg's helpers need.

    The check is on the capability, not on the path. A venv that exists but cannot import the
    package breaks the leg exactly as a missing venv does, and on another machine the path was
    never the interesting question. This is what makes the leg portable: any 3.x with the
    package installed satisfies it.
    """
    choice: Interpreter = resolve_interpreter(leg, standard)
    if not choice.imports:
        return Dependency("interpreter_imports", True, f"{choice.path} ({choice.source})")
    wanted = ", ".join(choice.imports)
    if not Path(choice.path).exists():
        return Dependency("interpreter_imports", False,
                          f"{choice.path} does not exist, so it cannot import {wanted}: "
                          f"{interpreter_hint(leg, choice)}")
    try:
        result = subprocess.run([choice.path, "-c", IMPORT_PROBE, *choice.imports],
                                capture_output=True, text=True, timeout=IMPORT_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        return Dependency("interpreter_imports", False,
                          f"{choice.path} could not be asked about {wanted}: {exc}")
    if result.returncode == 0:
        return Dependency("interpreter_imports", True,
                          f"{choice.path} ({choice.source}) imports {wanted}")
    trouble = result.stderr.strip().splitlines()
    return Dependency("interpreter_imports", False,
                      f"{choice.path} cannot import {wanted}: "
                      f"{trouble[-1] if trouble else 'no reason given'}; "
                      f"{interpreter_hint(leg, choice)}")


def unavailable(dependencies: tuple[Dependency, ...]) -> tuple[Dependency, ...]:
    return tuple(dependency for dependency in dependencies if not dependency.available)


def verify_bundled_data(standard: dict) -> list[str]:
    """Check every bundled dataset against its pinned hash. Returns problems."""
    problems = []
    for entry in get_dotted(standard, "data.bundled", []) or []:
        pinned = str(entry.get("sha256_16") or "")
        resolved = resolve_optional_path(str(entry.get("file") or ""))
        if resolved is None:
            problems.append(f"bundled dataset {entry.get('file')} is missing")
            continue
        actual = sha256_prefix(resolved)
        if pinned and actual != pinned:
            problems.append(f"bundled dataset {entry.get('file')} hash {actual} != {pinned}")
    return problems


def thinking_available(server: ServerFacts) -> tuple[bool, str]:
    """Whether the endpoint honours the thinking flag, and how we know."""
    if server.thinking_switch is True:
        return True, "the flag changes the output"
    if server.thinking_switch is False:
        return False, "the template ignores the flag"
    return True, "not measured; the flag is assumed to work"
