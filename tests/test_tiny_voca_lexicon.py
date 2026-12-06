"""Lexicon of phonetic spellings applied before eSpeak in the tiny-voca child (no model, no eSpeak needed)."""
import importlib.util
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(monkeypatch):
    # The stand-in modules leave sys.modules after the test: a module left there without a __spec__ made later
    # imports fail (torch._dynamo looks for onnxruntime with find_spec, reached from mlx_vlm through transformers).
    if "onnxruntime" not in sys.modules and importlib.util.find_spec("onnxruntime") is None:
        monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    tv = types.ModuleType("tiny_voca")
    tt = types.ModuleType("tiny_voca.text")
    tt.set_frontend = lambda name: None
    tv.text = tt
    monkeypatch.setitem(sys.modules, "tiny_voca", tv)
    monkeypatch.setitem(sys.modules, "tiny_voca.text", tt)
    spec = importlib.util.spec_from_file_location("tvf_essai", ROOT / "src/pli/gen/tiny_voca_child.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


LEX = {"entrees": [
    {"motif": r"\b[cC]-?3-?[pP][oO]\b", "casse": True, "graphie": "cé trois pé o"},
    {"motif": r"\bPLI\b", "casse": True, "graphie": "pé èl i"},
    {"motif": r"\bkrea\b", "casse": False, "graphie": "Kré-a"},
]}


def test_graphies(tmp_path, monkeypatch):
    m = load(monkeypatch)
    (tmp_path / "lexique.json").write_text(json.dumps(LEX), encoding="utf-8")
    r = m.lexicon(str(tmp_path))
    assert m.graphies("Bonjour C3PO, c3po.", r) == "Bonjour cé trois pé o, cé trois pé o."
    assert m.graphies("PLI tourne ; une pli.", r) == "pé èl i tourne ; une pli."
    assert m.graphies("Krea et KREA", r) == "Kré-a et Kré-a"


def test_without_lexicon_or_invalid(tmp_path, monkeypatch):
    m = load(monkeypatch)
    assert m.lexicon(str(tmp_path)) == []
    (tmp_path / "lexique.json").write_text("{pas du json", encoding="utf-8")
    assert m.lexicon(str(tmp_path)) == []
    assert m.graphies("PLI", []) == "PLI"


def test_rechargement(tmp_path, monkeypatch):
    m = load(monkeypatch)
    f = tmp_path / "lexique.json"
    f.write_text(json.dumps({"entrees": []}), encoding="utf-8")
    assert m.lexicon(str(tmp_path)) == []
    f.write_text(json.dumps(LEX) + " ", encoding="utf-8")   # size changes, so the signature changes
    assert len(m.lexicon(str(tmp_path))) == 3
