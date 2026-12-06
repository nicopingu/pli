"""Where the web page can be opened (PLI 6): printed at the start, by ``pli status`` and ``pli setup``, shown in the logs.

The machine's own address (``127.0.0.1``), then, when PLI listens on the network (``0.0.0.0`` or a LAN address), the
Bonjour name of the Mac (``scutil --get LocalHostName`` + ``.local``, which every Mac and most Linux machines resolve
on the LAN) and its IPv4 address. A plain name such as ``c3po`` may resolve through the box to an IPv6 address only,
where PLI does not listen: the ``.local`` name and the IP address are the ones to give.
"""

from __future__ import annotations

import socket
import subprocess
import sys
from typing import Any

LOCAL = ("127.0.0.1", "localhost", "::1")


def bonjour_name() -> str | None:
    if sys.platform == "darwin":
        try:
            name = subprocess.run(["/usr/sbin/scutil", "--get", "LocalHostName"], capture_output=True, text=True,
                                 timeout=2).stdout.strip()
            if name:
                return f"{name}.local"
        except (OSError, subprocess.SubprocessError):
            pass
    name = socket.gethostname().split(".")[0]
    return f"{name}.local" if name else None


def ip_lan() -> str | None:
    """The IPv4 address of the interface that leads out (no packet is sent)."""

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))
        ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None
    finally:
        s.close()


def urls(host: Any, port: Any, path: str = "/ui") -> dict[str, Any]:
    """``{"local": URL, "network": [URL, ...]}``; the network list is empty when PLI listens on this machine only."""

    port = int(port or 8080)
    host = str(host or "127.0.0.1")
    network: list[str] = []
    if host not in LOCAL:
        if host in ("0.0.0.0", "", "::"):
            for name in (bonjour_name(), ip_lan()):
                if name and f"http://{name}:{port}{path}" not in network:
                    network.append(f"http://{name}:{port}{path}")
        else:
            network.append(f"http://{host}:{port}{path}")
    return {"local": f"http://127.0.0.1:{port}{path}", "network": network}


def lines(host: Any, port: Any) -> list[str]:
    from pli import style

    u = urls(host, port)
    output = [style.puce(f"on this Mac: {style.link(u['local'])}")]
    output += [style.puce(f"from the network: {style.link(x)}") for x in u["network"]]
    if not u["network"]:
        output.append(style.puce("not reachable from the network (PLI listens on this Mac only: --host 0.0.0.0 opens it)"))
    return output


def announce(host: Any, port: Any, output=print) -> None:
    """The page's addresses, at a terminal in a box, in a log one line each (``[pli] web page: ...``)."""

    from pli import style

    if style.active():
        output(style.cadre(lines(host, port), "PLI web page"))
    else:
        u = urls(host, port)
        output(f"[pli] web page: {' | '.join([*u['network'], u['local']])}")


def redirect_to_page(h) -> None:
    """``GET /`` of a PLI that serves the page: to ``/ui`` (PLI 6: a browser pointed at the port finds the page)."""

    h.send_response(302)
    h.send_header("Location", "/ui")
    h.send_header("Content-Length", "0")
    h.end_headers()
