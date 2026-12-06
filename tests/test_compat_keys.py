"""PLI 7.7: English configuration keys and event fields, French names of 7.6 accepted one version."""

from __future__ import annotations

import json

from pli import compat_keys as ck


def test_old_keys_are_read_as_english_and_said_once(capsys):
    old = {"modeles": {"petit": {"memoire_go": 4, "chemin": "/m"}}, "defaut": "petit", "reserve_go": 2}
    new = ck.english(old, "catalogue-test.json")
    assert new == {"models": {"petit": {"memory_gb": 4, "path": "/m"}}, "default": "petit", "reserve_gb": 2}
    assert old["reserve_go"] == 2                                   # the object read is not changed
    err = capsys.readouterr().err
    assert "catalogue-test.json" in err and "memoire_go -> memory_gb" in err and "accepted until" in err
    ck.english(old, "catalogue-test.json")
    assert capsys.readouterr().err == ""                            # once per file and set of names


def test_english_wins_when_both_names_are_there():
    assert ck.english({"memoire_go": 1, "memory_gb": 2}, warn=False) == {"memory_gb": 2}


def test_names_chosen_by_the_user_are_kept():
    d = {"parametres": {"sabi · effort low": {"temperature?": 1.0, "nom": "x"}}, "env": {"etat": "1"},
         "argv": ["--voix", "v.json"], "voix": {"etat": {"modele": "drama3"}}}
    assert ck.english(d, warn=False) == {"parameters": {"sabi · effort low": {"temperature?": 1.0, "nom": "x"}},
                                         "env": {"etat": "1"}, "argv": ["--voix", "v.json"],
                                         "voice": {"etat": {"model": "drama3"}}}


def test_english_files_go_through_unchanged(capsys):
    d = {"models": [{"name": "a", "memory_gb": 3}], "main": {"alias": ["x"]}}
    assert ck.english(d, "multi.toml") == d and capsys.readouterr().err == ""


def test_out_adds_the_old_names_only_when_asked(monkeypatch):
    d = {"general_state": {"state": "loaded", "pending": 0}, "models": {"m": {"memory_gb": 4}}}
    monkeypatch.delenv("PLI_OLD_KEYS", raising=False)
    assert ck.out(d) is d
    monkeypatch.setenv("PLI_OLD_KEYS", "1")
    o = ck.out(d)
    assert o["general_etat"] == o["general_state"] and o["general_state"]["etat"] == "loaded"
    assert o["general_state"]["en_attente"] == 0 and o["modeles"]["m"]["memoire_go"] == 4
    assert json.loads(json.dumps(o))["general_state"]["state"] == "loaded"


def test_old_child_options_are_read():
    assert ck.argv_value(["py", "child_image.py", "--catalogue", "c.json"], "--catalog") == "c.json"
    assert ck.argv_value(["py", "child_image.py", "--catalog", "n.json", "--catalogue", "o.json"], "--catalog") == "n.json"
    assert ck.argv_value(["py", "child_audio.py", "--voix", "v.json"], "--voices") == "v.json"
    assert ck.argv_value(["py", "child_video.py", "--catalog"], "--catalog") is None


def test_every_old_name_has_one_english_name():
    assert all(o != n and n.isidentifier() for o, n in ck.OLD_TO_NEW.items())
    assert not set(ck.OLD_TO_NEW) & set(ck.OLD_TO_NEW.values())


def test_multi_toml_with_old_keys_reads_like_the_english_one(tmp_path):
    from pli.gen.multi import load_config

    old = tmp_path / "vieux.toml"
    old.write_text('[principal]\nnom = "m27"\nport = 10000\n\n[[modele]]\nnom = "aiguilleur"\nport = 10001\n'
                     'commande = "x {port}"\nmemoire_go = 6\ncharger_au_demarrage = false\n', encoding="utf-8")
    nine = tmp_path / "neuf.toml"
    nine.write_text('[main]\nname = "m27"\nport = 10000\n\n[[model]]\nname = "aiguilleur"\nport = 10001\n'
                    'command = "x {port}"\nmemory_gb = 6\nload_at_startup = false\n', encoding="utf-8")
    assert load_config(str(old)) == load_config(str(nine))


def test_two_lists_under_both_names_are_both_kept():
    d = ck.english({"model": [{"name": "a"}], "modele": [{"nom": "b"}]}, warn=False)
    assert d == {"model": [{"name": "a"}, {"name": "b"}]}
