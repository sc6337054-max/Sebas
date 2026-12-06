"""Composición final: escalado, efectos 2D, textos animados, subtítulos, audio y exportación H.264/AAC.

Uso:
  python3 componer.py --frames DIR --antes DIR --audio mezcla.wav --font Montserrat.ttf --out video.mp4
  python3 componer.py ... --still 435 --still-out portada.png   (sólo un fotograma)
"""
import argparse
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
FPS = 30
AMARILLO = (255, 212, 0)
BLANCO = (255, 255, 255)

# --------------------------------------------------------------- textos (en segundos)
# Subtítulos de la narración (una línea cada uno; palabras clave entre * en amarillo)
SUBS = [
    (0.98, 2.67, "¿Tu *MASCOTA* deja todo perdido"),
    (2.67, 3.80, "cada vez que come?"),
    (4.05, 5.50, "Descubre esta alfombrilla"),
    (5.50, 6.89, "para su rincón de comida"),
    (10.00, 11.70, "Ayuda a mantener su espacio"),
    (11.70, 12.58, "más *ORGANIZADO*"),
    (13.00, 14.59, "y con mucho más estilo"),
    (16.85, 18.20, "Encuéntrala en *AMAZON*"),
    (18.28, 19.96, "Tienes el enlace en el perfil"),
]
# Rótulos principales (zona superior)
TITULOS = [
    (0.00, 1.15, "¿OTRA VEZ?", 118, "pop"),
    (3.00, 4.30, "Hay una *SOLUCIÓN*", 84, "pop"),
    (7.00, 9.60, "30 × 50 cm", 104, "slide"),
    (12.40, 14.00, "Práctica y bonita", 80, "pop"),
    (15.45, 16.85, "Un pequeño cambio|para su día a día", 56, "fade_alto"),
    (17.00, 19.00, "DESCÚBRELA EN *AMAZON*", 70, "pop"),
]


def font(path, size, weight=700):
    f = ImageFont.truetype(path, size)
    try:
        f.set_variation_by_axes([weight])
    except Exception:
        pass
    return f


def ease_out_back(x):
    x = min(max(x, 0), 1)
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def smooth(x):
    x = min(max(x, 0), 1)
    return x * x * (3 - 2 * x)


def parse_runs(txt):
    """'Hay una *SOLUCIÓN*' -> [(texto, color)]"""
    runs, hl = [], False
    for part in txt.split("*"):
        if part:
            runs.append((part, AMARILLO if hl else BLANCO))
        hl = not hl
    return runs


def text_layer(txt, size, fontpath, weight=800, stroke=0):
    """Devuelve RGBA con el texto (multi-línea con '|') y sombra suave."""
    f = font(fontpath, size, weight)
    lines = txt.split("|")
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    widths, heights = [], []
    for ln in lines:
        w = sum(tmp.textlength(t, font=f) for t, _ in parse_runs(ln))
        widths.append(w)
        heights.append(size * 1.18)
    tw, th = int(max(widths)) + 40, int(sum(heights)) + 40
    txt_img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(txt_img)
    y = 20
    for ln, w in zip(lines, widths):
        x = (tw - w) / 2
        for t, col in parse_runs(ln):
            d.text((x, y), t, font=f, fill=col + (255,), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
            x += d.textlength(t, font=f)
        y += size * 1.18
    # sombra
    a = txt_img.split()[3]
    sh = Image.new("RGBA", (tw + 40, th + 40), (0, 0, 0, 0))
    sh_a = Image.new("L", (tw + 40, th + 40), 0)
    sh_a.paste(a, (22, 26))
    sh_a = sh_a.filter(ImageFilter.GaussianBlur(9)).point(lambda v: int(v * 0.75))
    sh.putalpha(sh_a)
    out = Image.new("RGBA", (tw + 40, th + 40), (0, 0, 0, 0))
    out.alpha_composite(sh)
    out.alpha_composite(txt_img, (20, 20))
    return out


_cache = {}


def cached_text(txt, size, fontpath, weight=800):
    k = (txt, size, weight)
    if k not in _cache:
        _cache[k] = text_layer(txt, size, fontpath, weight)
    return _cache[k]


def place(canvas, layer, cx, cy, scale=1.0, alpha=1.0):
    if alpha <= 0.01:
        return
    if abs(scale - 1) > 0.01:
        layer = layer.resize((max(1, int(layer.width * scale)), max(1, int(layer.height * scale))), Image.LANCZOS)
    if alpha < 0.999:
        a = layer.split()[3].point(lambda v: int(v * alpha))
        layer = layer.copy()
        layer.putalpha(a)
    canvas.alpha_composite(layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)))


def pill(canvas, txt, fontpath, x, y, size=30, alpha=1.0, anchor="lt"):
    f = font(fontpath, size, 600)
    d = ImageDraw.Draw(canvas)
    w = d.textlength(txt, font=f)
    pad_x, pad_y = 20, 11
    bw, bh = int(w + 2 * pad_x), int(size * 1.25 + 2 * pad_y)
    if anchor == "ct":
        x = int(x - bw / 2)
    box = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    bd = ImageDraw.Draw(box)
    bd.rounded_rectangle((0, 0, bw - 1, bh - 1), radius=bh // 2, fill=(0, 0, 0, int(150 * alpha)))
    bd.text((pad_x, pad_y - 2), txt, font=f, fill=(255, 255, 255, int(255 * alpha)))
    canvas.alpha_composite(box, (x, y))


def arrow(canvas, tip, angle_deg, length=170, alpha=1.0):
    """Flecha amarilla con sombra; tip = punta."""
    a = math.radians(angle_deg)
    dx, dy = math.cos(a), math.sin(a)
    px, py = -dy, dx
    tx, ty = tip
    hl, hw, sw = 62, 46, 18
    bx, by = tx - dx * hl, ty - dy * hl
    sx, sy = tx - dx * length, ty - dy * length
    poly = [(sx + px * sw / 2, sy + py * sw / 2), (bx + px * sw / 2, by + py * sw / 2), (bx + px * hw, by + py * hw),
            (tx, ty), (bx - px * hw, by - py * hw), (bx - px * sw / 2, by - py * sw / 2), (sx - px * sw / 2, sy - py * sw / 2)]
    sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).polygon([(x + 4, y + 6) for x, y in poly], fill=(0, 0, 0, int(160 * alpha)))
    sh = sh.filter(ImageFilter.GaussianBlur(7))
    canvas.alpha_composite(sh)
    lay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(lay).polygon(poly, fill=AMARILLO + (int(255 * alpha),))
    canvas.alpha_composite(lay)


# --------------------------------------------------------------- imagen
def load(path, size):
    im = Image.open(path).convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
        im = im.filter(ImageFilter.UnsharpMask(radius=1.6, percent=45, threshold=2))
    return im


def hblur(arr, L):
    """Desenfoque de movimiento horizontal (caja) de longitud L px."""
    L = int(L)
    if L < 2:
        return arr
    a = arr.astype(np.float32)
    c = np.cumsum(np.pad(a, ((0, 0), (L, 0), (0, 0)), mode="edge"), axis=1)
    out = (c[:, L:] - c[:, :-L]) / L
    return np.clip(out, 0, 255).astype(np.uint8)


def grade(arr, vign):
    a = arr.astype(np.float32) / 255.0
    # curva en S suave + ligera calidez
    a = a + 0.06 * (a - 0.5) * (1 - np.abs(2 * a - 1))
    a[..., 0] *= 1.015
    a[..., 2] *= 0.985
    a *= vign[..., None]
    return np.clip(a * 255, 0, 255).astype(np.uint8)


def make_vignette():
    y, x = np.mgrid[0:H, 0:W]
    r = np.sqrt(((x - W / 2) / (W * 0.75)) ** 2 + ((y - H / 2) / (H * 0.75)) ** 2)
    return (1 - 0.16 * np.clip(r - 0.35, 0, 1) ** 1.5).astype(np.float32)


def compose(f, a, vign):
    t = f / FPS
    main = load(os.path.join(a.frames, f"{f:04d}.png"), (W, H))
    arr = np.asarray(main)
    # barrido rápido (3-4 s): desenfoque direccional según velocidad de giro de la cámara
    if 90 <= f < 106:
        u = (f - 90) / 30
        speed = math.sin(math.pi * min(u / 0.45, 1)) if f < 103 else max(0, 1 - (f - 103) / 3)
        arr = hblur(arr, 6 + 170 * speed)
    # comparación ANTES / DESPUÉS (14-16 s)
    if 420 <= f < 480:
        e_in = smooth((f - 420) / 6)
        e_out = smooth((f - 450) / 20) if f >= 450 else 0.0
        wl = int(round(540 * e_in * (1 - e_out)))
        if wl > 0:
            out = arr.copy()
            left = np.asarray(load(os.path.join(a.antes, f"{min(f, 449):04d}.png"), (540, H)))
            out[:, :wl] = left[:, 540 - wl:540]
            rw = W - wl
            c0 = (W - rw) // 2
            out[:, wl:] = arr[:, c0:c0 + rw]
            out[:, max(wl - 3, 0):wl + 3] = 255
            arr = out
    vign = vign
    arr = grade(arr, vign)
    canvas = Image.fromarray(arr).convert("RGBA")
    # tarjeta final (19-20 s): oscurecer la parte superior, producto visible abajo
    if f >= 568:
        k = smooth((f - 568) / 8)
        g = np.linspace(0.78, 0.0, H) ** 1.2
        g = np.clip(g + 0.12, 0, 0.85)
        ov = np.zeros((H, W, 4), np.uint8)
        ov[..., 3] = (g[:, None] * 255 * k).astype(np.uint8)
        canvas.alpha_composite(Image.fromarray(ov, "RGBA"))
    fp = a.font
    # ---------------- rótulos
    for t0, t1, txt, size, anim in TITULOS:
        if t0 <= t < t1:
            lay = cached_text(txt, size, fp)
            fin = (t - t0) * FPS
            fout = (t1 - t) * FPS
            alpha = min(1.0, fout / 4)
            if anim == "pop":
                sc = 0.6 + 0.4 * ease_out_back(fin / 8)
                alpha *= min(1.0, fin / 3)
                place(canvas, lay, W / 2, 470, sc, alpha)
            elif anim == "slide":
                x = W / 2 - 60 * (1 - smooth(fin / 9))
                alpha *= smooth(fin / 7)
                place(canvas, lay, x, 470, 1.0, alpha)
                sub = cached_text("Alfombrilla ZEAVOLA", 44, fp, 600)
                place(canvas, sub, W / 2, 370, 1.0, alpha * smooth((fin - 4) / 8))
            else:
                alpha *= smooth(fin / 8)
                place(canvas, lay, W / 2, 330 if anim == "fade_alto" else 470, 1.0, alpha)
    # ---------------- ANTES / DESPUÉS
    if 420 <= f < 470:
        al = smooth((f - 422) / 5) * (1 - smooth((f - 452) / 8))
        place(canvas, cached_text("ANTES", 74, fp), 270, 470, 1.0, al * (1 if f < 452 else 1 - smooth((f - 450) / 4)))
        place(canvas, cached_text("DESPUÉS", 74, fp), 810, 470, 1.0, al)
        lab = cached_text("Demostración ilustrativa", 36, fp, 600)
        place(canvas, lab, W / 2, 1460, 1.0, al * 0.9)
    # ---------------- flecha hacia el enlace (18-19,6 s)
    if 540 <= f < 590:
        k = smooth((f - 540) / 6) * (1 - smooth((f - 584) / 6))
        bob = 18 * math.sin((f - 540) / FPS * 2 * math.pi * 2.2)
        arrow(canvas, (250 - bob * 0.6, 1580 + bob), 112, 200, k)
    # ---------------- tarjeta final
    if f >= 570:
        k = smooth((f - 570) / 6)
        place(canvas, cached_text("ENLACE EN EL *PERFIL*|O *DESCRIPCIÓN*", 76, fp), W / 2, 520,
              0.85 + 0.15 * ease_out_back((f - 570) / 8), k)
        brand = cached_text("Compra Inteligente", 50, fp, 700)
        place(canvas, brand, W / 2, 760, 1.0, smooth((f - 574) / 6))
        pill(canvas, "Publicidad · Enlace de afiliado", fp, W / 2, 830, 34, smooth((f - 574) / 6), anchor="ct")
    # ---------------- subtítulos de la narración
    for t0, t1, txt in SUBS:
        if t0 <= t < t1 and not (f >= 570):
            fin = (t - t0) * FPS
            fout = (t1 - t) * FPS
            al = min(1.0, fin / 3, fout / 2 + 0.3)
            lay = cached_text(txt, 58, fp, 800)
            y = 1335 + 14 * (1 - smooth(fin / 4))
            place(canvas, lay, W / 2, y, 1.0, al)
    # ---------------- aviso de publicidad (siempre visible)
    if f < 572:
        pill(canvas, "Publicidad · Enlace de afiliado", fp, 48, 150, 31, 1.0)
    return canvas.convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--antes", required=True)
    ap.add_argument("--audio", default="")
    ap.add_argument("--font", required=True)
    ap.add_argument("--out", default="anuncio.mp4")
    ap.add_argument("--still", type=int, default=-1)
    ap.add_argument("--still-out", default="")
    ap.add_argument("--range", default="0-599")
    a = ap.parse_args()
    vign = make_vignette()
    if a.still >= 0:
        compose(a.still, a, vign).save(a.still_out)
        return
    f0, f1 = map(int, a.range.split("-"))
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if a.audio:
        cmd += ["-i", a.audio, "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "17", "-profile:v", "high", "-level", "4.1",
            "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-frames:v", str(f1 - f0 + 1), "-t", f"{(f1 - f0 + 1) / FPS:.3f}", a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(f0, f1 + 1):
        p.stdin.write(compose(f, a, vign).tobytes())
    p.stdin.close()
    p.wait()
    print("ok", a.out)


if __name__ == "__main__":
    main()
