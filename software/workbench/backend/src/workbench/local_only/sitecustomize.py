"""Keeps a viewer's web server on this PC.

Python imports ``sitecustomize`` by itself at startup. The workbench puts this folder on the
PYTHONPATH of the play programs, because their Viser server listens on every network interface
and has no login.
"""

from asyncio import base_events

_create_server = base_events.BaseEventLoop.create_server


def _create_local_server(self, protocol_factory, host=None, port=None, **options):
    if options.get("sock") is None:
        host = "127.0.0.1"
    return _create_server(self, protocol_factory, host, port, **options)


base_events.BaseEventLoop.create_server = _create_local_server
