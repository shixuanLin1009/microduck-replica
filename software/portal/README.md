# Service menu

The start page for the web services on one PC, such as the [MicroDuck workbench](../workbench/README.md). It is a separate program that depends on none of them, so it stays up when a service is stopped, and it shows which ones are running. It only shows links; it cannot start or stop a service.

## Start it

You need Linux and [uv](https://docs.astral.sh/uv/). There is nothing to build or install.

```bash
cd software/portal
./start.sh               # http://127.0.0.1:8100, this PC only
./start.sh --tailscale   # also at http://<Tailscale IP>:8100/ for your Tailscale devices
```

To leave the port out of the address, let Tailscale pass port 80 on. This needs `sudo` once, a free port 80, and stays set after a restart:

```bash
sudo tailscale serve --bg --tcp=80 tcp://localhost:8100
```

`sudo tailscale serve --tcp=80 off` should undo it. `tailscale serve reset` also removes entries of other programs.

## Add a service

Add an entry to `services.toml`, which the first start creates from `services.example.toml`. No restart is needed: the page shows it within a few seconds.

```toml
[[services]]
name = "New service"
icon = "📷"
description = "What it is for"
port = 8300
pass_on = true
```

- The service must serve its page at `/` on its own port. Links use the address you opened the menu under.
- `pass_on = true` is for a service that listens on `127.0.0.1` only: the menu passes the port on to your Tailscale devices, as long as the menu runs with `--tailscale`. Leave it out when the service opens itself to Tailscale, as the workbench does. Otherwise both want the same address, and the service may fail to start.

Ports in use here: 8100 menu, 8200 workbench, 8000, 8001 and 4200 arm console.

## Security

There is no login. This PC, your Tailscale devices and people you shared the PC with in Tailscale can open the menu **and every service that is passed on**, so list only services that may be opened without a password or have their own. Other devices are refused, including those on the same local network. Visitors who come through port 80 reach the menu as `127.0.0.1`, so there Tailscale alone decides who gets in.

## How it is built

`portal.py` uses only Python's standard library. The page is styled by [Pico CSS](https://picocss.com) 2.1.1 (MIT), kept here unchanged as `pico.min.css` (`pico.jade.min.css` of the npm package `@picocss/pico`), so it works without internet.

## Tests

```bash
cd software/portal && python3 -m unittest -v
```

They cover the page, the checks and the passing on of ports, with stand-in services. The browser test of the workbench opens the menu too.

On the PC (2026-12-25), next to the workbench and the arm console: both services shown as running, links in both directions work over the PC's Tailscale address, and other addresses are refused. Not tested: from a second computer, and passing on a real service (the arm console has its own `tailscale serve` entry).
