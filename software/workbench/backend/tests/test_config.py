from pathlib import Path

import pytest

from workbench.config import MAX_SOCKET_PATH, Config


def config_with(length: int) -> Config:
    """Settings whose control socket has a path of this many bytes."""
    state_dir = Path("/" + "x" * (length - len("//viewer/control.sock")))
    return Config.model_validate({"server": {"state_dir": state_dir}})


def test_state_dir_must_leave_room_for_the_control_socket():
    config_with(MAX_SOCKET_PATH).resolved()
    with pytest.raises(ValueError, match="state_dir is 1 bytes too long"):
        config_with(MAX_SOCKET_PATH + 1).resolved()
