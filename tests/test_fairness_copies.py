"""The Equite copies of the script children are the module's (pli/server/fairness.py)."""

from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "pli"


def _cls(text: str) -> str:
    start = text.index("class Fairness:")
    end = text.find("# --- end of the Equite copy ---", start)
    return text[start:end if end >= 0 else None].rstrip()


def test_copies_are_verbatim():
    ref = _cls((SRC / "server" / "fairness.py").read_text())
    for name in ("child_image.py", "child_audio.py"):
        assert _cls((SRC / "gen" / name).read_text()) == ref, name


def test_image_child_works_through_a_slice_once_it_has_points(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("fils_image_t", SRC / "gen" / "child_image.py")
    m = importlib.util.module_from_spec(spec)
    import sys
    monkeypatch.setitem(sys.modules, spec.name, m)
    spec.loader.exec_module(m)
    flag = tmp_path / "general"
    flag.write_text("")
    obj = type("M", (), {})()
    obj.flag, obj.waits = str(flag), 0
    obj.check = lambda: None
    obj.annulation_requested = lambda: True              # waits end at once in the test
    obj.fairness = m.Fairness(points=1, slice_s=30)
    m.Engine.wait(obj)                          # 1st: yields, a point
    assert obj.fairness.points == 1
    m.Engine.wait(obj)                          # 2nd: works through (slice starts)
    assert obj.fairness.points == 1 and obj.fairness.start is not None
