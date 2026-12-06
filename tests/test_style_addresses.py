"""PLI 6: readable CLI output (pli/style.py) and the addresses of the web page (webui/addresses.py)."""

from __future__ import annotations

import io
import re

import pytest

from pli import style
from pli.webui import addresses
from tests.test_gen_multi import factory  # noqa: F401 - the fixture
from tests.test_gen_parent import call
from tests.test_web_ui_parent import page


class Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def _mode_nine(monkeypatch):
    monkeypatch.setattr(style, "_mode", None)
    monkeypatch.setattr(style, "_from_file", lambda: None)


def test_plain_text_outside_terminal_and_with_no_color(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert style.ok("x", io.StringIO()) == "OK x" and style.ko("x", io.StringIO()) == "FAILED x"
    assert "\033[" in style.ok("x", Tty())
    monkeypatch.setenv("NO_COLOR", "1")
    assert style.ok("x", Tty()) == "OK x" and style.cadre(["a"], "T", Tty()) == "T\na"


def test_variable_read_then_removed_from_environment(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    env = {"PLI_CLI_STYLE": "plain"}
    assert style.mode(env) == "plain" and "PLI_CLI_STYLE" not in env


def test_terminal_frame(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(style, "_mode", "auto")
    text = style.cadre(["- une ligne", "- deux"], "Titre", Tty())
    lines = text.splitlines()
    assert lines[0].startswith("┌─") and lines[-1].startswith("└") and len(lines) == 4
    assert len({len(re.sub(r"\033\[[0-9;]*m", "", l)) for l in lines}) == 1     # one width for the whole box


def test_addresses(monkeypatch):
    monkeypatch.setattr(addresses, "bonjour_name", lambda: "c3po.local")
    monkeypatch.setattr(addresses, "ip_lan", lambda: "192.168.1.72")
    assert addresses.urls("127.0.0.1", 8080) == {"local": "http://127.0.0.1:8080/ui", "network": []}
    assert addresses.urls("0.0.0.0", 8080)["network"] == ["http://c3po.local:8080/ui", "http://192.168.1.72:8080/ui"]
    assert addresses.urls("192.168.1.72", 9000)["network"] == ["http://192.168.1.72:9000/ui"]
    vu = []
    addresses.announce("0.0.0.0", 8080, vu.append)               # not a terminal here: one log line
    assert vu == ["[pli] web page: http://c3po.local:8080/ui | http://192.168.1.72:8080/ui | http://127.0.0.1:8080/ui"]


def test_root_redirects_to_page(factory):
    p = factory(key="cle-de-test-pli6")
    page(p)
    code, headers, _ = call(p.port, "/", method="GET", headers={"Host": "127.0.0.1"})
    assert code == 302 and headers["location"] == "/ui"
    assert call(p.port, "/running", method="GET")[0] == 401  # the rest keeps its API key


def test_show_status_page(monkeypatch):
    from pli.install import commands

    monkeypatch.setattr(addresses, "ip_lan", lambda: None)
    vu = []
    commands.show_page(8080, vu.append)
    assert "http://127.0.0.1:8080/ui" in vu[0] and "not open to the network" in vu[0]
