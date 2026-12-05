"""`hai_context` still imports, as an alias of `context` (rename plan R2; removed in R7).

Each check runs in a fresh interpreter: import order is what the alias has to survive."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"


def run(script: str, *flags: str) -> str:
    done = subprocess.run(
        [sys.executable, *flags, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_the_old_module_is_the_very_new_module():
    assert run(
        """
import hai_context.tokenjuice as old
import context.tokenjuice as new
assert old is new and new.__spec__.name.startswith("context"), new.__spec__
import hai_context, context
assert hai_context is context
print("ok")
"""
    ) == "ok"


def test_a_patch_on_the_old_name_changes_the_new_module():
    assert run(
        """
from unittest import mock
import context.tokenjuice as new
with mock.patch("hai_context.tokenjuice._now", lambda: "patched"):
    assert new._now() == "patched"
assert new._now() != "patched"
print("ok")
"""
    ) == "ok"


def test_the_old_main_module_runs_the_new_code_without_serving():
    # run_name is not "__main__", so main() is defined but never called
    assert run(
        """
import runpy
ns = runpy.run_module("hai_context.__main__", run_name="not_main")
assert callable(ns["main"]) and ns["__file__"].endswith("context/__main__.py"), ns["__file__"]
print("ok")
"""
    ) == "ok"


def test_importing_the_old_name_warns_about_nothing():
    run("import hai_context.app", "-W", "error")


def test_the_plain_name_is_this_repos_package_not_another_folder_called_context():
    # `context` is also a checkout folder in the composition root, on sys.path for some root code
    got = run(
        """
import context
assert context.__file__ is not None, "namespace package"
print(context.__file__)
"""
    )
    assert Path(got).resolve().parent == (SRC / "context").resolve()
