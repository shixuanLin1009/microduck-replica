import pytest

from workbench.system import _program


@pytest.mark.parametrize(
    ("command", "name"),
    [
        ("/home/a b/.venv/bin/python3", "python3"),
        ("/usr/share/cursor/cursor --type=gpu-process --dir=/home/a/.config/Cursor", "cursor"),
        ("[Not Found]", "[Not Found]"),
    ],
)
def test_program_is_named_without_its_arguments(command, name):
    assert _program(command) == name
