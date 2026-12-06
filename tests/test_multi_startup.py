"""PLI 7.6.4 (Nicolas 28/11: « pouvoir spécifier comment PLI démarre et avec quels modèles »): [startup]."""

from __future__ import annotations

import pytest

from pli.gen import external, multi, gate
from tests.test_gen_multi import factory  # noqa: F401 - the fixture
from tests.test_gen_parent import wait
from tests.test_multi_exclusive import EXCLUSIVE, chat

BASE = """
[multi]
dossier_etat = "%s"
%s
[principal]
nom = "qwen"
alias = ["q27"]
[[modele]]
nom = "aiguilleur"
port = 10001
commande = ["x", "{port}"]
[[modele]]
nom = "inkling"
port = 10002
commande = ["x", "{port}"]
exclusive = true
charger_au_demarrage = false
%s
"""


def _cfg(tmp_path, multi_extra="", end=""):
    f = tmp_path / "multi.toml"
    f.write_text(BASE % (tmp_path / "etat", multi_extra, end))
    return multi.load_config(str(f))


def test_defaults_follow_the_models(tmp_path, monkeypatch):
    monkeypatch.delenv("PLI_STARTUP_MAIN", raising=False)
    monkeypatch.delenv("PLI_STARTUP_LOAD", raising=False)
    st = _cfg(tmp_path)["multi"]["startup"]
    assert st["main"] == "main" and st["load"] == ["aiguilleur"] and not st["explicit"]
    assert _cfg(tmp_path, "keep_last_served = true")["multi"]["startup"]["main"] == "last"


def test_startup_section_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("PLI_STARTUP_MAIN", raising=False)
    monkeypatch.delenv("PLI_STARTUP_LOAD", raising=False)
    st = _cfg(tmp_path, end='[startup]\nmain = "inkling"\nload = []\n')["multi"]["startup"]
    assert st == {"main": "inkling", "load": [], "explicit": True}
    assert _cfg(tmp_path, end='[startup]\nmain = "q27"\n')["multi"]["startup"]["main"] == "main"
    monkeypatch.setenv("PLI_STARTUP_MAIN", "none")
    monkeypatch.setenv("PLI_STARTUP_LOAD", "")
    st = _cfg(tmp_path, end='[startup]\nmain = "inkling"\nload = ["aiguilleur"]\n')["multi"]["startup"]
    assert st["main"] == "none" and st["load"] == []


@pytest.mark.parametrize("end, pattern", [('[startup]\nmain = "x"\n', "main"), ('[startup]\nload = ["inkling"]\n', "exclusive"),
                                        ('[startup]\nload = ["qwen"]\n', "load")])
def test_startup_refused(tmp_path, monkeypatch, end, pattern):
    monkeypatch.delenv("PLI_STARTUP_MAIN", raising=False)
    monkeypatch.delenv("PLI_STARTUP_LOAD", raising=False)
    with pytest.raises(ValueError, match=pattern):
        _cfg(tmp_path, end=end)


def test_without_a_main_model_the_first_request_loads_it(factory):
    p = factory(extra_ext=EXCLUSIVE, wait_ext=False)
    r = p.router
    assert r.start_without_main() and p.gate.state == gate.DE_COTE and r.unload_manuel
    assert r.check_inactivity() is None                 # nothing asked: nothing loads
    assert chat(p)[0] == 200                               # the first request for the 27B loads it
    wait(lambda: p.gate.state == gate.LOADED and not r.unload_manuel, message="27B loaded")


def test_an_exclusive_main_at_start(factory):
    p = factory(extra_ext=EXCLUSIVE, wait_ext=False)
    r = p.router
    x = p.externes["aiguilleur"]
    assert r.start_main("aiguilleur") == "aiguilleur"
    wait(lambda: x.state == external.READY and p.gate.state == gate.DE_COTE, message="exclusive main")
