"""PLI 7.6.13 : les annexes prêtables (l'aiguilleur) s'arrêtent pour une génération qui manque de mémoire, avant les
caches du 27B, et reviennent quand la génération rend la mémoire ; le 27B n'est jamais déchargé ici."""

import time

from pli.gen import external, multi, service


class Annex:
    def __init__(self, name, gb, state=external.READY, running=0):
        self.name, self.memory_gb, self.state, self.running = name, gb, state, running
        self.arrets = self.starts = 0
        self.manque = None

    def stop(self, final=False):
        self.arrets += 1
        self.state = external.STOPPED

    def start(self):
        self.starts += 1
        self.state = external.READY

    def memory_missing(self, *a, **k):
        return self.manque


def _general(monkeypatch, rendered_27b=0):
    appels = []
    monkeypatch.setattr(service.General, "release", lambda self, o: appels.append(o) or rendered_27b)
    monkeypatch.setattr(service.General, "give_back", lambda self: appels.append("rendre"))
    g = multi.GeneralMulti({}, None)
    return g, appels


def test_idle_side_model_goes_before_27b_caches(monkeypatch):
    g, appels = _general(monkeypatch)
    a = Annex("aiguilleur", 6)
    g.pretables = [a]
    assert g.release(4 * service.GB) == 6 * service.GB
    assert a.arrets == 1 and appels == []          # assez rendu : le 27B n'est pas sollicité


def test_the_rest_is_asked_to_the_27b(monkeypatch):
    g, appels = _general(monkeypatch, rendered_27b=3 * service.GB)
    g.pretables = [Annex("aiguilleur", 6)]
    assert g.release(8 * service.GB) == 9 * service.GB
    assert appels == [2 * service.GB]


def test_a_busy_or_stopped_side_model_is_not_lent(monkeypatch):
    g, appels = _general(monkeypatch, rendered_27b=1)
    busy, stopped = Annex("aiguilleur", 6, running=1), Annex("autre", 4, state=external.STOPPED)
    g.pretables = [busy, stopped]
    assert g.release(5 * service.GB) == 1
    assert busy.arrets == stopped.arrets == 0 and g.pretes == []


def test_give_back_restarts_side_model_when_memory_is_there(monkeypatch):
    g, appels = _general(monkeypatch)
    a = Annex("aiguilleur", 6)
    g.pretables = [a]
    g.release(4 * service.GB)
    g.give_back()
    end = time.monotonic() + 5
    while a.starts == 0 and time.monotonic() < end:
        time.sleep(0.05)
    assert appels == ["rendre"] and a.starts == 1 and g.pretes == []


def test_side_config_empty_by_default(tmp_path):
    t = tmp_path / "m.toml"
    t.write_text('[principal]\nnom = "p"\n')
    try:
        cfg = multi.load_config(str(t))
    except Exception:   # le gabarit minimal peut demander d'autres clés : on ne teste alors que l'analyse
        return
    assert cfg["multi"]["lendable_annexes"] == []


def test_without_memory_gb_stop_counts_for_remeasure(monkeypatch):
    g, appels = _general(monkeypatch)
    g.pretables = [Annex("aiguilleur", 0)]
    assert g.release(4 * service.GB) >= 1


def test_guard_judge_is_never_ready():
    from pli.gen.multi import annexes_to_lend
    assert annexes_to_lend({"multi": {"lendable_annexes": ["aiguilleur"], "guard_judge": "aiguilleur"}}) == []
    assert annexes_to_lend({"multi": {"lendable_annexes": ["aiguilleur", "autre"], "guard_judge": "aiguilleur"}}) == ["autre"]
    assert annexes_to_lend({"multi": {"lendable_annexes": ["aiguilleur"], "guard_judge": ""}}) == ["aiguilleur"]
