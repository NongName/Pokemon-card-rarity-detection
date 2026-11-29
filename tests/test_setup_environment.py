"""Check setup portability without downloading packages or requiring Windows."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest


def load_setup():
    path = Path(__file__).resolve().parents[1] / "setup_environment.py"
    spec = importlib.util.spec_from_file_location("pokemon_setup", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("platform,relative_python", [
    ("win32", "Scripts/python.exe"),
    ("darwin", "bin/python"),
    ("linux", "bin/python"),
])
def test_setup_uses_the_extracted_folder_with_spaces(tmp_path, monkeypatch, platform, relative_python):
    setup = load_setup()
    root = tmp_path / "Pokemon Detective Rarity Card"
    root.mkdir()
    (root / "requirements.txt").write_text("streamlit\n")
    monkeypatch.setattr(setup, "ROOT", root)
    elsewhere = tmp_path / "another directory"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with patch.object(setup.sys, "version_info", (3, 12, 0)), \
         patch.object(setup.sys, "platform", platform), \
         patch.object(setup.venv, "EnvBuilder") as builder, \
         patch.object(setup.subprocess, "run") as run:
        assert setup.main() == 0
    builder.return_value.create.assert_called_once_with(root / ".venv-web")
    command = run.call_args_list[-1]
    assert command.args[0] == [str(root / ".venv-web" / relative_python), "-m", "pip", "install", "-r", str(root / "requirements.txt")]
    assert command.kwargs["check"] is True


def test_wrong_python_stops_before_creating_environment():
    setup = load_setup()
    with patch.object(setup.sys, "version_info", (3, 13, 0)), \
         patch.object(setup.venv, "EnvBuilder") as builder, \
         patch.object(setup.subprocess, "run") as run:
        assert setup.main() == 1
    builder.assert_not_called()
    run.assert_not_called()


def test_existing_environment_is_reused(tmp_path, monkeypatch):
    setup = load_setup()
    (tmp_path / "requirements.txt").write_text("streamlit\n")
    executable = tmp_path / ".venv-web" / "bin" / "python"
    executable.parent.mkdir(parents=True)
    executable.touch()
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    with patch.object(setup.sys, "version_info", (3, 12, 0)), \
         patch.object(setup.sys, "platform", "linux"), \
         patch.object(setup.venv, "EnvBuilder") as builder, \
         patch.object(setup.subprocess, "run"):
        assert setup.main() == 0
    builder.assert_not_called()
