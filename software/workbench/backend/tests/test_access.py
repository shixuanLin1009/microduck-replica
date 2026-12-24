import asyncio

import pytest
from fastapi.testclient import TestClient

from workbench import access
from workbench.app import create_app


@pytest.mark.parametrize(
    ("peer", "status"),
    [("127.0.0.1", 200), ("100.101.102.103", 200), ("192.168.1.7", 403), ("100.63.0.1", 403)],
)
def test_only_this_pc_and_tailscale_devices_get_in(config, peer, status):
    app = create_app(config)
    with TestClient(app, base_url="http://100.101.102.1:8200", client=(peer, 5)) as client:
        assert client.get("/api/jobs").status_code == status


def test_other_projects_are_passed_on_for_trusted_devices(monkeypatch):
    async def ask(port: int) -> bytes:
        reader, writer = await asyncio.open_connection("127.0.0.2", port)
        writer.write(b"hello")
        writer.write_eof()
        try:
            return await reader.read()
        except ConnectionResetError:
            return b""
        finally:
            writer.close()

    async def answer(reader, writer):
        writer.write(b"got " + await reader.read())
        writer.close()

    async def check():
        async with await asyncio.start_server(answer, "127.0.0.1", 0) as page:
            port = page.sockets[0].getsockname()[1]
            # 127.0.0.2 stands in for the Tailscale address.
            async with access.forward("127.0.0.2", port):
                assert await ask(port) == b"got hello"
                monkeypatch.setattr(access, "is_trusted_peer", lambda _: False)
                assert await ask(port) == b""
                # A taken port must not stop the workbench from starting.
                async with access.forward("127.0.0.2", port):
                    pass

    asyncio.run(check())
