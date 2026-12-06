"""Efectos de sonido sintetizados + mezcla final (voz, música, efectos).

Los tiempos de los efectos se calculan a partir de la propia animación (rebotes de croquetas,
pisadas del gato, colocación de alfombrilla y comederos), así que están sincronizados al fotograma.

Uso: python3 mezcla.py AUDIO_DIR
Salida: AUDIO_DIR/mezcla_previa.wav (antes de normalizar) y AUDIO_DIR/efectos.wav, AUDIO_DIR/voz_pista.wav
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import bpy  # noqa: F401  (necesario para mathutils)
import historia as Hst
from animacion import simulate_kibble, FPS
import escena as E

SR = 48000
N = int(SR * 20.0)
rng = np.random.default_rng(7)

# Momentos de cada frase de la voz (s). El guion completo se reparte sobre los planos.
VOZ_T = {"v1": 0.98, "v2": 4.05, "v3": 10.0, "v4": 13.0, "v5": 16.85, "v6": 18.28}


def hp(x, fc):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(X * ((f / fc) ** 2 / np.sqrt(1 + (f / fc) ** 4)), len(x))


def lp(x, fc):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(X / np.sqrt(1 + (f / fc) ** 4), len(x))


def bp(x, lo, hi):
    return hp(lp(x, hi), lo)


def add(buf, sig, t, g=1.0, pan=0.0):
    i = int(round(t * SR))
    if i >= N:
        return
    if sig.ndim == 1:
        l, r = np.cos((pan + 1) * np.pi / 4) * 1.414, np.sin((pan + 1) * np.pi / 4) * 1.414
        sig = np.stack([sig * l, sig * r])
    m = min(sig.shape[1], N - i)
    buf[:, i:i + m] += sig[:, :m] * g


# ------------------------------------------------------------------ efectos
def tick(strength=1.0, soft=False):
    """Croqueta contra madera (o alfombrilla si soft)."""
    n = int(0.06 * SR); t = np.arange(n) / SR
    nz = rng.standard_normal(n) * np.exp(-t * (900 if not soft else 500))
    s = bp(nz, 1500 if not soft else 500, 7000 if not soft else 2500)
    f = rng.uniform(2300, 3200) if not soft else rng.uniform(700, 1000)
    s += np.sin(2 * np.pi * f * t) * np.exp(-t * 160) * (0.35 if not soft else 0.2)
    return s * strength


def crunch():
    n = int(0.09 * SR); t = np.arange(n) / SR
    s = np.zeros(n)
    for _ in range(rng.integers(3, 7)):
        k = int(rng.uniform(0, 0.06) * SR)
        m = int(0.008 * SR)
        g = np.zeros(n); g[k:k + m] = rng.standard_normal(min(m, n - k)) * np.exp(-np.arange(min(m, n - k)) / SR * 500)
        s += g
    return bp(s, 1200, 6500)


def paw():
    n = int(0.12 * SR); t = np.arange(n) / SR
    s = lp(rng.standard_normal(n), 380) * np.exp(-t * 45) + np.sin(2 * np.pi * 95 * t) * np.exp(-t * 40) * 0.3
    return s


def clink(f0=2350):
    n = int(1.4 * SR); t = np.arange(n) / SR
    s = np.zeros(n)
    for ratio, amp, dec in ((1.0, 1.0, 5.5), (2.76, 0.55, 8), (5.40, 0.3, 12), (8.93, 0.15, 18), (0.53, 0.35, 7)):
        s += amp * np.sin(2 * np.pi * f0 * ratio * t + rng.random() * 6) * np.exp(-t * dec)
    hit = bp(rng.standard_normal(n), 2000, 9000) * np.exp(-t * 250) * 0.6
    thud = lp(rng.standard_normal(n), 250) * np.exp(-t * 35) * 0.8
    return (s * 0.22 + hit + thud) * 0.8


def whoosh(dur, up=True):
    n = int(dur * SR); t = np.arange(n) / SR
    nz = rng.standard_normal(n)
    u = t / dur
    env = np.sin(np.pi * u) ** 2
    lo, hi = bp(nz, 200, 1500), bp(nz, 1500, 7000)
    k = u if up else 1 - u
    s = (lo * (1 - k) + hi * k) * env
    pan = np.linspace(-0.7, 0.7, n)
    return np.stack([s * np.cos((pan + 1) * np.pi / 4), s * np.sin((pan + 1) * np.pi / 4)]) * 1.414


def mat_place():
    """Colocación de la alfombrilla: aire desplazado + golpe suave y satisfactorio."""
    n = int(0.6 * SR); t = np.arange(n) / SR
    air = lp(rng.standard_normal(n), 900) * np.exp(-t * 9) * 0.6
    thump = np.sin(2 * np.pi * (70 + 40 * np.exp(-t * 30)) * t) * np.exp(-t * 14)
    slap = bp(rng.standard_normal(n), 600, 3500) * np.exp(-t * 60) * 0.35
    return air + thump + slap


def pop():
    n = int(0.12 * SR); t = np.arange(n) / SR
    f = 600 + 900 * np.exp(-t * 40)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 35) * 0.5


def chime():
    n = int(1.6 * SR); t = np.arange(n) / SR
    s = 0
    for m, d in ((88, 0.0), (93, 0.07)):
        f = 440 * 2 ** ((m - 69) / 12)
        tt = np.clip(t - d, 0, None)
        s = s + np.sin(2 * np.pi * f * tt) * np.exp(-tt * 3) * (t >= d)
    return s * 0.4


# ------------------------------------------------------------------ eventos a partir de la animación
def bounce_times(f0, traj, surface_z=0.0039):
    out = []
    zprev, vprev = None, None
    for i, (p, r) in enumerate(traj):
        z = p[2]
        if zprev is not None:
            v = z - zprev
            if vprev is not None and vprev < -1e-4 and v >= -1e-5:
                out.append((f0 + i, abs(vprev) * FPS))
            vprev = v
        zprev = z
    return out


def main(adir):
    sfx = np.zeros((2, N))
    floor = lambda x, y: 0.0
    matsurf = lambda x, y: E.MAT_GROSOR if (abs(x) < 0.25 and abs(y) < 0.15) else 0.0
    falls = [(3, simulate_kibble((0.128, -0.072, 0.058), (0.06, -0.42, 0.32), (9, 14, 4), floor, 120), False),
             (309, simulate_kibble((0.14, -0.07, 0.062), (0.12, -0.38, 0.30), (11, -8, 6), matsurf, 300), True),
             (337, simulate_kibble((0.115, -0.075, 0.060), (-0.02, -0.33, 0.26), (-7, 12, 3), matsurf, 270), True)]
    ev = []
    for f0, traj, soft in falls:
        for i, (fr, v) in enumerate(bounce_times(f0, traj)[:4]):
            g = min(1.0, v / 1.2) * (1.0 if i == 0 else 0.6 ** i)
            add(sfx, tick(1.0, soft), fr / FPS, 0.55 * g + 0.05, 0.2)
            ev.append(("croqueta", fr))
    # mano recoge croqueta
    add(sfx, tick(0.5), 74 / FPS, 0.25, -0.2)
    # masticar (planos cercanos)
    for f in list(range(0, 60, 9)) + list(range(304, 452, 9)):
        if 92 <= f < 300:
            continue
        add(sfx, crunch(), f / FPS + rng.uniform(-0.02, 0.02), 0.10 if f < 60 or 300 <= f < 360 else 0.06, 0.1)
    # barrido de transición
    add(sfx, whoosh(0.55), 90 / FPS, 0.30)
    # alfombrilla
    add(sfx, whoosh(0.5, up=False)[0] * 0.5, 124 / FPS, 0.25, 0.0)
    add(sfx, mat_place(), Hst.F_MAT_DOWN / FPS - 0.01, 0.55)
    ev.append(("alfombrilla", Hst.F_MAT_DOWN))
    # comederos
    add(sfx, clink(2350), Hst.F_BOWL_L_DOWN / FPS, 0.42, -0.3)
    add(sfx, clink(2210), Hst.F_BOWL_R_DOWN / FPS, 0.42, 0.3)
    # pisadas del gato (aterrizaje de cada pata)
    d = Hst.CatDirector()
    prev = {}
    for f in range(Hst.F_WALK0, 600):
        for leg, (pos, lift, u) in d.walk[f]["feet"].items():
            if prev.get(leg, 0) > 0 and lift == 0:
                add(sfx, paw(), f / FPS, 0.16 if f < 470 else 0.09, 0.3 if leg[0] == "R" else -0.3)
            prev[leg] = lift
    # transiciones de la comparación
    add(sfx, whoosh(0.4), 13.85, 0.22)
    add(sfx, whoosh(0.5, up=False), 14.95, 0.18)
    # textos
    for t in (0.05, 7.0, 12.0, 17.0):
        add(sfx, pop(), t, 0.12)
    add(sfx, chime(), 19.0, 0.12)

    # ---------------- voz
    info = json.load(open(f"{adir}/voz.json"))
    voz = np.zeros((2, N))
    active = np.zeros(N)
    for k, t in VOZ_T.items():
        x, sr = sf.read(f"{adir}/{k}.wav")
        x = resample_poly(x, SR, sr)
        # ecualización ligera: quitar graves, presencia
        x = hp(x, 90)
        x = x + 0.25 * bp(x, 2500, 6000)
        add(voz, x, t, 1.0)
        i0, i1 = int(t * SR), min(int((t + len(x) / SR) * SR), N)
        active[i0:i1] = 1
    # compresión suave de la voz (RMS)
    win = int(0.03 * SR)
    rms = np.sqrt(np.convolve(voz.mean(0) ** 2, np.ones(win) / win, mode="same")) + 1e-6
    thr = 0.08
    gain = np.where(rms > thr, (thr / rms) ** 0.35, 1.0)
    voz *= gain
    voz /= np.max(np.abs(voz)) + 1e-9

    # ---------------- música con "ducking" bajo la voz
    mus, sr = sf.read(f"{adir}/musica.wav")
    mus = mus.T[:, :N]
    duck = np.convolve(active, np.ones(int(0.25 * SR)) / int(0.25 * SR), mode="same")
    duck = np.clip(duck * 1.5, 0, 1)
    mus_g = 10 ** ((-15.0 - 7.0 * duck) / 20)
    mix = voz * 10 ** (-4.0 / 20) + mus * mus_g + sfx * 10 ** (-6 / 20)
    sf.write(f"{adir}/voz_pista.wav", voz.T.astype(np.float32), SR)
    sf.write(f"{adir}/efectos.wav", (sfx / (np.max(np.abs(sfx)) + 1e-9)).T.astype(np.float32), SR)
    sf.write(f"{adir}/mezcla_previa.wav", mix.T.astype(np.float32), SR, subtype="FLOAT")
    json.dump({"voz": VOZ_T, "duraciones": {k: v["dur"] for k, v in info.items()}, "eventos": ev},
              open(f"{adir}/tiempos.json", "w"), indent=1)
    print("ok")


if __name__ == "__main__":
    main(sys.argv[1])
