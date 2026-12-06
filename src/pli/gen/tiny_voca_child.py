"""tiny-voca child (19/11/2026): Shyrka's voice (a 4.5 M-parameter model, 24 kHz) on onnxruntime, on the CPU.

Started by child_audio.py with the tiny-voca venv's interpreter (`python -I`), one process per audio engine. Protocol on
stdin/stdout: one JSON line per request {"texte": ..., "vitesse": 1.0}; reply: one JSON line {"n": number of samples,
"taux": 24000, "rechargee": bool} then n little-endian float32; on error {"erreur": "..."} without data.
The model and its voice are private (never published): this file holds only the code, the model's folder is given as an
argument (--dossier: shyrka-tiny-voca.onnx + shyrka-tiny-voca.json, written by the Shyrka conversation's export).
Reloading: before each request, the size and date of both files are compared; if they changed (a new export), the
onnxruntime session is reloaded (after the files are stable for 1 s). If the reload fails, the old session is kept.
Phonemes: tiny_voca.text (eSpeak NG fr, TINY_VOCA_LANG=fr, set_frontend("espeak")), sentence by sentence, like r2d2's dire.py.
"""
import json
import os
import re
import sys
import time

os.environ.setdefault("TINY_VOCA_LANG", "fr")
os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + "/opt/homebrew/bin" + os.pathsep + "/usr/local/bin"
sys.dont_write_bytecode = True
import numpy as np                      # noqa: E402
import onnxruntime as ort               # noqa: E402
from tiny_voca import text as T         # noqa: E402

T.set_frontend("espeak")
NAME = "shyrka-tiny-voca"
PAUSE_S = 0.15
LEVEL_DB = -18.0
CRETE = 0.95


def signature(directory: str):
    s = []
    for ext in (".onnx", ".json"):
        st = os.stat(os.path.join(directory, NAME + ext))
        s.append((st.st_size, st.st_mtime_ns))
    return tuple(s)


class Model:
    def __init__(self, directory: str, gen_child: int) -> None:
        self.directory, self.gen_child = directory, gen_child
        self.sig = None
        self.session = None
        self.cfg = None
        self.load()

    def load(self) -> None:
        sig = signature(self.directory)
        cfg = json.load(open(os.path.join(self.directory, NAME + ".json"), encoding="utf-8"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.gen_child
        session = ort.InferenceSession(os.path.join(self.directory, NAME + ".onnx"), so, providers=["CPUExecutionProvider"])
        self.session, self.cfg, self.sig = session, cfg, sig

    def a_changed(self) -> bool:
        try:
            return signature(self.directory) != self.sig
        except OSError:
            return False

    def check(self) -> bool:
        """Reloads if the files changed (and have been stable for 1 s); True if reloaded."""
        if not self.a_changed():
            return False
        a = signature(self.directory)
        time.sleep(1.0)
        if signature(self.directory) != a:
            time.sleep(2.0)
        try:
            self.load()
            return True
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"tiny-voca : rechargement impossible, ancien modele garde ({e})\n")
            sys.stderr.flush()
            self.sig = a                      # do not retry at each request while the files do not move
            return False


LEXICON = "lexique.json"   # optional, next to the model: {"entrees": [{"motif": regex, "casse": bool, "graphie": str}]}
_lex = {"sig": None, "rules": []}


def lexicon(directory: str):
    """Phonetic spellings applied to the text before eSpeak (proper nouns eSpeak reads wrong).
    Reloaded when the file changes; a missing or invalid file means no rules (the voice keeps working)."""
    path = os.path.join(directory, LEXICON)
    try:
        st = os.stat(path)
        sig = (st.st_size, st.st_mtime_ns)
    except OSError:
        _lex.update(sig=None, rules=[])
        return []
    if sig != _lex["sig"]:
        rules = []
        try:
            for e in json.load(open(path, encoding="utf-8")).get("entrees", []):
                rules.append((re.compile(e["motif"], 0 if e.get("casse") else re.IGNORECASE), str(e["graphie"])))
        except (OSError, ValueError, KeyError, re.error) as err:
            print(f"tiny-voca: lexicon ignored ({err})", file=sys.stderr, flush=True)
            rules = []
        _lex.update(sig=sig, rules=rules)
    return _lex["rules"]


def graphies(t: str, rules) -> str:
    for pattern, spelling in rules:
        t = pattern.sub(spelling, t)
    return t


def phrases(t: str):
    return [p.strip() for p in re.split(r"(?<=[.!?…;:])\s+", t.strip()) if re.search(r"\w", p)]


def synthesis(m: Model, text: str, speed: float) -> np.ndarray:
    summarize = lambda v: np.array([v], dtype=np.float32)
    sr = m.cfg["sample_rate"]
    out = []
    for p in phrases(graphies(text, lexicon(m.directory))):
        try:
            ph = T.phonemize(p)
        except Exception:  # noqa: BLE001
            continue
        ids, st = ph.ids[:m.cfg["max_tokens"]], ph.stress[:m.cfg["max_tokens"]]
        y = m.session.run(["audio"], {"tokens": np.array([ids], np.int64), "stress": np.array([st], np.int64),
                                      "voice": np.array([0], np.int64), "speed": summarize(speed), "pitch_shift": summarize(0.0),
                                      "pitch_range": summarize(1.0)})[0].reshape(-1)
        out += [y, np.zeros(int(PAUSE_S * sr), np.float32)]
    if not out:
        return np.zeros(int(0.2 * sr), np.float32)
    y = np.concatenate(out)
    mx = float(np.abs(y).max())
    if mx > 1e-6:
        sp = y[np.abs(y) > 0.1 * mx]
        rms = float(np.sqrt((sp ** 2).mean())) if sp.size else mx
        y = y * min(10 ** (LEVEL_DB / 20) / max(rms, 1e-9), CRETE / mx)
    return y.astype(np.float32)


def main() -> None:
    directory, gen_child = None, 4
    a = sys.argv[1:]
    while a:
        o = a.pop(0)
        if o == "--dossier":
            directory = os.path.expanduser(a.pop(0))
        elif o == "--fils":
            gen_child = int(a.pop(0))
    if not directory:
        sys.exit("--dossier requis")
    output = sys.stdout.buffer
    m = Model(directory, gen_child)
    output.write((json.dumps({"pret": True, "rate": m.cfg["sample_rate"]}) + "\n").encode())
    output.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            rech = m.check()
            y = synthesis(m, str(d["text"]), float(d.get("speed") or 1.0))
            output.write((json.dumps({"n": int(y.size), "rate": m.cfg["sample_rate"], "reloaded": rech}) + "\n").encode())
            output.write(y.astype("<f4").tobytes())
        except Exception as e:  # noqa: BLE001
            output.write((json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n").encode())
        output.flush()


if __name__ == "__main__":
    main()
