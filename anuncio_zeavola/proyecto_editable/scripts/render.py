"""Render de fotogramas.

Uso:
  python3 render.py --variant principal --frames 0-599 --out DIR [--pct 67] [--spp 16] [--nohair] [--border]
  python3 render.py --save-blend escena.blend         # guarda la escena editable

--border renderiza sólo la mitad central (para los paneles de la comparación).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402

import historia as Hst  # noqa: E402


def parse_frames(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            step = 1
            if ":" in part:
                part, st = part.split(":")
                step = int(st)
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1, step))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="principal")
    ap.add_argument("--frames", default="0")
    ap.add_argument("--out", default="frames")
    ap.add_argument("--pct", type=int, default=67)
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--nohair", action="store_true")
    ap.add_argument("--border", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--save-blend", default="")
    a = ap.parse_args()

    t0 = time.time()
    scn = Hst.Escena(hair=not a.nohair, variant=a.variant)
    sc = scn.sc
    sc.render.resolution_percentage = a.pct
    sc.cycles.samples = a.spp
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.render.use_persistent_data = True
    if a.border:
        sc.render.use_border = True
        sc.render.use_crop_to_border = True
        sc.render.border_min_x, sc.render.border_max_x = 0.25, 0.75
        sc.render.border_min_y, sc.render.border_max_y = 0.0, 1.0
    print(f"ESCENA lista en {time.time() - t0:.1f}s", flush=True)
    if a.save_blend:
        scn.set_frame(0)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save_blend), compress=True)
        print("guardado", a.save_blend)
        return
    os.makedirs(a.out, exist_ok=True)
    for f in parse_frames(a.frames):
        fp = os.path.join(a.out, f"{f:04d}.png")
        if a.skip_existing and os.path.exists(fp):
            continue
        t = time.time()
        shot = scn.set_frame(f)
        sc.render.filepath = fp
        bpy.ops.render.render(write_still=True)
        print(f"FRAME {f} {shot} {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
