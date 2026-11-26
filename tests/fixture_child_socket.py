"""An agent that opens a TCP connection the way any model client does and
reports whether the transport will notice a dead peer (88e88dab)."""
from __future__ import annotations

import os
import socket


class OpensAConnection:
    def invoke(self, task: str) -> str:
        port = int(os.environ["FIXTURE_LISTEN_PORT"])
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            on = sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
        return "keepalive" if on else "no keepalive"


def build() -> OpensAConnection:
    return OpensAConnection()
