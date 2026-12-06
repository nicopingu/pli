"""essai_rows.py : RowDecode pas à pas (prompt par mlx_lm, puis pas d'un jeton et fenêtres), durées et exactitude."""
import sys, time
from pathlib import Path
import mlx.core as mx
from pli.families.minicpm5_moe import model as fam
from pli.engine.lane_engine import LaneEngine

lane, tok = fam.load(Path(sys.argv[1]), check=False)
ids = tok.apply_chat_template([{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number, iteratively."}],
                              add_generation_prompt=True, enable_thinking=False)
base = lane.make_cache()
t = time.perf_counter(); h = lane.prefill(mx.array([ids]), base); mx.eval(h); print(f"prompt {len(ids)} jetons : {time.perf_counter()-t:.2f} s", flush=True)
nxt = int(mx.argmax(lane.head(h[:, -1:])[0, -1]).item())
copy = LaneEngine.copy_single_cache
c = copy(base)
out, ts, serial = [], [], []
tk = nxt
for i in range(24):
    t = time.perf_counter()
    hh = lane.hidden(mx.array([tk]), c); lg = lane.head(hh); mx.eval(lg)
    ts.append(time.perf_counter() - t)
    serial.append(lg[0, -1])
    out.append(tk)
    tk = int(mx.argmax(lg[0, -1]).item())
    if i == 0:
        print(f"premier pas {ts[0]*1000:.0f} ms", flush=True)
print("texte :", repr(tok.decode(out)), flush=True)
s = sorted(ts[3:]); print(f"pas d'un jeton : {s[len(s)//2]*1000:.1f} ms", flush=True)
for w in (2, 4, 8):
    cc = copy(base)
    t = time.perf_counter(); lg = lane.head(lane.hidden(mx.array(out[:w]), cc)); mx.eval(lg); dt = time.perf_counter() - t
    eq = [bool(mx.array_equal(lg[0, i], serial[i]).item()) for i in range(w)]
    cc = copy(base); t = time.perf_counter(); mx.eval(lane.head(lane.hidden(mx.array(out[:w]), cc))); dt2 = time.perf_counter() - t
    print(f"fenêtre {w} : identiques {eq} ; {dt2*1000:.1f} ms", flush=True)
