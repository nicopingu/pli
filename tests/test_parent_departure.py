"""PLI 7.6: a client that closes its connection (end of stream, not only a reset) cancels its request."""

from __future__ import annotations

import socket

from pli.gen import parent


def test_end_of_stream_is_a_disconnect():
    a, b = socket.socketpair()
    b.close()
    assert parent.Relay._client_gone(a)
    a.close()


def test_bytes_are_not_a_disconnect():
    a, b = socket.socketpair()
    b.sendall(b"GET")
    assert not parent.Relay._client_gone(a)
    assert a.recv(3) == b"GET"                       # peeked, not consumed
    a.close(); b.close()


def test_broken_connection_is_a_disconnect():
    a, b = socket.socketpair()
    b.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
    b.close()
    assert parent.Relay._client_gone(a)
    a.close()
