import asyncio
import http.client
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import portal


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "services.toml")

    def write(self, *entries: str):
        self.path.write_text("".join(f"[[services]]\n{entry}\n" for entry in entries), "utf-8")


class Menu(Files):
    def setUp(self):
        super().setUp()
        self.server = portal.make_server("127.0.0.1", 0, self.path)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def get(self, path="/", host="100.101.102.103"):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        connection.request("GET", path, headers={"Host": host})
        answer = connection.getresponse()
        body = answer.read().decode()
        connection.close()
        return answer.status, body

    def test_links_use_the_visitors_address_and_show_what_runs(self):
        with socket.create_server(("127.0.0.1", 0)) as running, socket.socket() as closed:
            closed.bind(("127.0.0.1", 0))  # taken but not listening
            on, off = running.getsockname()[1], closed.getsockname()[1]
            self.write(f'name = "A<b>"\nport = {on}', f'name = "B"\nport = {off}')
            status, body = self.get(host="100.101.102.103:8100")
        self.assertEqual(status, 200)
        first, second = body.split("<article>")[1:]
        self.assertIn(f'href="http://100.101.102.103:{on}/"', first)
        self.assertIn("A&lt;b&gt;", first)
        self.assertIn("執行中", first)
        self.assertIn(f":{off}/", second)
        self.assertIn("還沒啟動", second)

    def test_a_new_service_appears_without_a_restart(self):
        self.write('name = "A"\nport = 1')
        self.assertNotIn("New", self.get("/services")[1])
        self.write('name = "A"\nport = 1', 'name = "New"\nport = 2')
        self.assertIn("New", self.get("/services")[1])

    def test_a_mistake_in_the_file_is_shown(self):
        for entry in ('name = "A"', 'name = "A"\nport = "80"', 'name = "A"\nport = 0', "name ="):
            with self.subTest(entry):
                self.write(entry)
                status, body = self.get()
                self.assertEqual(status, 200)
                self.assertIn("設定檔有錯誤", body)

    def test_unknown_visitors_names_and_pages_are_refused(self):
        self.write()
        self.assertEqual(self.get(host="pc.tail1.ts.net")[0], 200)
        self.assertEqual(self.get(host="evil.example")[0], 400)
        self.assertEqual(self.get("/portal.py")[0], 302)
        self.assertEqual(self.get("/pico.min.css")[0], 200)
        with mock.patch.object(portal, "is_trusted_peer", lambda _: False):
            self.assertEqual(self.get()[0], 403)

    def test_only_this_pc_and_tailscale_devices_are_trusted(self):
        for address, trusted in (
            ("127.0.0.1", True),
            ("100.101.102.103", True),
            ("192.168.1.7", False),
            ("100.63.0.1", False),
        ):
            self.assertEqual(portal.is_trusted_peer(address), trusted, address)

    def test_the_example_is_valid(self):
        self.assertEqual(len(portal.load(portal.HERE / "services.example.toml")), 2)


class PassOn(Files):
    def test_ports_follow_the_file(self):
        async def ask(port: int) -> bytes:
            # 127.0.0.2 stands in for the Tailscale address.
            reader, writer = await asyncio.open_connection("127.0.0.2", port)
            try:
                writer.write(b"hello")
                writer.write_eof()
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
                self.write(f'name = "A"\nport = {port}\npass_on = true')
                task = asyncio.create_task(portal.keep_passing_on("127.0.0.2", self.path))
                await asyncio.sleep(0.1)
                self.assertEqual(await ask(port), b"got hello")
                with mock.patch.object(portal, "is_trusted_peer", lambda _: False):
                    self.assertEqual(await ask(port), b"")
                self.path.write_text("[[services", "utf-8")  # half written
                await asyncio.sleep(0.1)
                self.assertEqual(await ask(port), b"got hello")
                self.write(f'name = "A"\nport = {port}')
                await asyncio.sleep(0.1)
                with self.assertRaises(ConnectionRefusedError):
                    await ask(port)
                task.cancel()

        with mock.patch.object(portal, "CHECK_EVERY", 0.02), self.assertLogs("portal"):
            asyncio.run(check())


if __name__ == "__main__":
    unittest.main()
