"""Portada 1080x1920 a partir de un fotograma renderizado.

Uso: python3 portada.py --frame RUTA/0300.png --font ../fuentes/Montserrat.ttf --out ../../portada.png
"""
import argparse

import numpy as np
from PIL import Image

import componer as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True)
    ap.add_argument("--font", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    im = C.load(a.frame, (C.W, C.H))
    arr = C.grade(np.asarray(im), C.make_vignette())
    # degradado oscuro arriba y abajo para que el texto se lea
    y = np.arange(C.H)[:, None, None] / C.H
    shade = 1 - 0.45 * np.clip((0.36 - y) / 0.36, 0, 1) ** 1.4 - 0.35 * np.clip((y - 0.78) / 0.22, 0, 1) ** 1.4
    arr = np.clip(arr.astype(np.float32) * shade, 0, 255).astype(np.uint8)
    canvas = Image.fromarray(arr).convert("RGBA")
    C.place(canvas, C.cached_text("¿Tu *MASCOTA* deja|todo perdido?", 92, a.font), C.W / 2, 420)
    C.place(canvas, C.cached_text("Hay una *SOLUCIÓN*", 66, a.font), C.W / 2, 610)
    C.place(canvas, C.cached_text("Alfombrilla ZEAVOLA · 30 × 50 cm", 50, a.font, 700), C.W / 2, 1640)
    C.pill(canvas, "Publicidad · Enlace de afiliado", a.font, 48, 150, 31, 1.0)
    canvas.convert("RGB").save(a.out)
    print("ok", a.out)


if __name__ == "__main__":
    main()
