"""Copies the DiT block tensors of the MLX H3 video model (AdaLN projections excepted) into one safetensors file on the
internal SSD, byte for byte (PLI 7.6, lot 6: the blocks read at every denoising step must sit on a fast disk; the
AdaLN projections are read once per run and stay on the Intenso)."""
import json, os, struct, sys, time
from pli.gen.image_flux_stream import Index, read_tensor
src, dst = sys.argv[1], os.path.expanduser(sys.argv[2])
ix = Index(src)
names = sorted((n for n in ix.tenseurs if n.startswith("blocks.") and ".adaln_proj." not in n),
              key=lambda n: (int(n.split(".")[1]), n))
header, pos = {"__metadata__": {"format": "mlx", "pli": "h3mlx blocks without adaln, copied from " + src}}, 0
for n in names:
    f, off, nbytes, dt, forme = ix.tenseurs[n]
    header[n] = {"dtype": dt, "shape": list(forme), "data_offsets": [pos, pos + nbytes]}
    pos += nbytes
h = json.dumps(header, separators=(",", ":")).encode()
h += b" " * ((8 - len(h) % 8) % 8)
tmp = os.path.join(dst, "blocks.safetensors.part")
t0 = time.time()
with open(tmp, "wb") as out:
    out.write(struct.pack("<Q", len(h)) + h)
    done = 0
    for i, n in enumerate(names):
        out.write(read_tensor(ix.tenseurs[n]).tobytes())
        done += ix.tenseurs[n][2]
        if i % 50 == 0:
            print(f"{done / 2**30:.1f} / {pos / 2**30:.1f} Gio, {time.time() - t0:.0f} s", flush=True)
os.replace(tmp, os.path.join(dst, "blocks.safetensors"))
print(f"fini : {len(names)} tenseurs, {pos / 2**30:.2f} Gio en {time.time() - t0:.0f} s", flush=True)
