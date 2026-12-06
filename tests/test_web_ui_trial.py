"""PLI 7.6.4: the page's Try tab uses the admin session (no API key typed); the search works once unlocked."""

from __future__ import annotations

from email.message import Message

from tests.test_web_ui import get, session, ui  # noqa: F401 - the fixture


def _en_tetes(d):
    m = Message()
    for k, v in d.items():
        m[k] = v
    return m


def test_session_and_csrf_open_the_api(ui):  # noqa: F811
    s = session(ui)
    assert ui.session_api(_en_tetes(s))
    assert not ui.session_api(_en_tetes({"Cookie": s["Cookie"]}))                    # the cookie alone: no
    assert not ui.session_api(_en_tetes({"Cookie": s["Cookie"], "X-PLI-CSRF": "x"}))
    assert not ui.session_api(_en_tetes({"X-PLI-CSRF": s["X-PLI-CSRF"]}))
    assert not ui.session_api(_en_tetes({"Cookie": "pli_ui=nothing", "X-PLI-CSRF": s["X-PLI-CSRF"]}))


def test_search_with_the_session_from_the_network(ui, monkeypatch):  # noqa: F811
    from pli.gen import lora_search
    monkeypatch.setattr(lora_search, "search", lambda text, **kw: {"results": [], "errors": {}})
    monkeypatch.setattr(type(ui.tokens), "has_hash", property(lambda self: True))   # a password is set
    s = session(ui)
    c = get(ui, "/ui/api/search?q=flux", headers={"Cookie": s["Cookie"]}, ip="192.168.1.84")
    assert c.status == 200, c.json
    c = get(ui, "/ui/api/search?q=flux", headers={"Cookie": s["Cookie"]})
    assert c.status == 200, c.json


def test_the_multi_parent_lets_the_page_session_in(ui):  # noqa: F811
    """The multi parent checks the keys: the session of the page (cookie and CSRF) is let in, a bare cookie is not."""
    from types import SimpleNamespace

    from pli.gen.multi import Router

    class Store:
        enabled = True

        def match(self, headers):
            return None

    s = session(ui)
    r = Router.__new__(Router)
    r.p = SimpleNamespace(app=SimpleNamespace(auth=Store(), webui=ui))
    r._token = lambda: "x"
    ok = SimpleNamespace(headers=_en_tetes(s), client_address=("192.168.1.84", 1))
    assert r._allowed(ok)
    output = []
    refuse = SimpleNamespace(headers=_en_tetes({"Cookie": s["Cookie"]}), client_address=("192.168.1.84", 1),
                             close_connection=False, rfile=None, send_response=output.append,
                             send_header=lambda *a: None, end_headers=lambda: None,
                             wfile=SimpleNamespace(write=lambda b: None))
    r._empty = lambda h: None
    assert not r._allowed(refuse) and output == [401]
