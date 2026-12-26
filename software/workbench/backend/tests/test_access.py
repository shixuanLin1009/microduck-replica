import pytest
from fastapi.testclient import TestClient

from workbench.app import create_app


@pytest.mark.parametrize(
    ("peer", "status"),
    [("127.0.0.1", 200), ("100.101.102.103", 200), ("192.168.1.7", 403), ("100.63.0.1", 403)],
)
def test_only_this_pc_and_tailscale_devices_get_in(config, peer, status):
    app = create_app(config)
    with TestClient(app, base_url="http://100.101.102.1:8200", client=(peer, 5)) as client:
        assert client.get("/api/jobs").status_code == status
