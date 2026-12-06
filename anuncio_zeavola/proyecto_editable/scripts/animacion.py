"""Animación procedural: marcha del gato, comportamiento, croquetas y manos.

Todo el movimiento se calcula por fotograma (30 fps) a partir de funciones deterministas,
de modo que cualquier fotograma se puede volver a renderizar de forma idéntica.
"""
import math

import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion

FPS = 30.0


# ------------------------------------------------------------------ utilidades
def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def smoother(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (x * 6 - 15) + 10)


def lerp(a, b, t):
    return a + (b - a) * t


def vlerp(a, b, t):
    return tuple(lerp(x, y, t) for x, y in zip(a, b))


def keys(f, ks, ease=smooth):
    """Interpola una lista [(frame, valor)] con curvas suaves. valor: float o tupla."""
    if f <= ks[0][0]:
        return ks[0][1]
    for (f0, v0), (f1, v1) in zip(ks, ks[1:]):
        if f <= f1:
            t = ease((f - f0) / max(f1 - f0, 1e-9))
            if isinstance(v0, tuple):
                return vlerp(v0, v1, t)
            return lerp(v0, v1, t)
    return ks[-1][1]


def noise1(t, seed=0.0):
    """Ruido suave 1D (suma de senos inconmensurables)."""
    return (math.sin(t * 1.7 + seed) * 0.5 + math.sin(t * 2.9 + seed * 2.1) * 0.3 +
            math.sin(t * 5.3 + seed * 0.7) * 0.2)


# ------------------------------------------------------------------ trayectorias
class Path:
    """Polilínea 2D densa parametrizada por longitud de arco."""

    def __init__(self, pts):
        P = np.asarray(pts, float)
        d = np.linalg.norm(np.diff(P, axis=0), axis=1)
        self.P = P
        self.s = np.concatenate([[0], np.cumsum(d)])
        self.length = self.s[-1]

    @staticmethod
    def line(a, b, n=50):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return [a + (b - a) * i / n for i in range(n + 1)]

    @staticmethod
    def arc(c, r, a0, a1, n=80):
        return [np.array([c[0] + r * math.cos(a0 + (a1 - a0) * i / n), c[1] + r * math.sin(a0 + (a1 - a0) * i / n)])
                for i in range(n + 1)]

    def pos(self, s):
        if s <= 0:
            t = self.tangent(0)
            return self.P[0] + t * s
        if s >= self.length:
            t = self.tangent(self.length)
            return self.P[-1] + t * (s - self.length)
        return np.array([np.interp(s, self.s, self.P[:, 0]), np.interp(s, self.s, self.P[:, 1])])

    def tangent(self, s):
        e = 0.01
        s0 = min(max(s - e, 0), self.length - 2 * e)
        a = np.array([np.interp(s0, self.s, self.P[:, 0]), np.interp(s0, self.s, self.P[:, 1])])
        b = np.array([np.interp(s0 + 2 * e, self.s, self.P[:, 0]), np.interp(s0 + 2 * e, self.s, self.P[:, 1])])
        t = b - a
        return t / max(np.linalg.norm(t), 1e-9)

    def heading(self, s):
        t = self.tangent(s)
        return math.atan2(t[1], t[0])


# ------------------------------------------------------------------ marcha
LEGS = {  # contacto neutro local (x, y), fase, es_delantera
    "LH": ((-0.152, 0.05), 0.00, False),
    "LF": ((0.138, 0.046), 0.25, True),
    "RH": ((-0.152, -0.05), 0.50, False),
    "RF": ((0.138, -0.046), 0.75, True),
}
DUTY = 0.62
STRIDE = 0.30


class GaitSim:
    """Simulación de pisadas fotograma a fotograma sobre una secuencia de (path, s)."""

    def __init__(self):
        self.phase = 0.0
        self.feet = {}

    def neutral(self, path, s, leg):
        (lx, ly), _, _ = LEGS[leg]
        p = path.pos(s + lx)
        h = path.heading(s + lx)
        n = np.array([-math.sin(h), math.cos(h)])
        return p + n * ly

    def run(self, frames, path_of, s_of):
        """Devuelve dict frame -> {"feet": {leg: (pos2d, lift, u)}, "phase", "moving"}."""
        out = {}
        prev_s = None
        still = 0
        settle_order = ["RF", "LH", "LF", "RH"]
        settle_i = 0
        for f in frames:
            path = path_of(f)
            s = s_of(f)
            if prev_s is None:
                for leg in LEGS:
                    self.feet[leg] = {"plant": self.neutral(path, s, leg), "swing": None}
                ds = 0.0
            else:
                ds = s - prev_s
            prev_s = s
            moving = abs(ds) > 2e-4
            still = 0 if moving else still + 1
            direction = 1.0 if ds >= 0 else -1.0
            old_phase = self.phase
            if moving:
                self.phase += abs(ds) / STRIDE
            # asentamiento: parado, sin pasos en curso -> mover el pie más desplazado
            if still > 2 and all(self.feet[l]["swing"] is None for l in LEGS):
                for k in range(4):
                    leg = settle_order[(settle_i + k) % 4]
                    d = np.linalg.norm(self.feet[leg]["plant"] - self.neutral(path, s, leg))
                    if d > 0.025:
                        self.feet[leg]["swing"] = {"from": self.feet[leg]["plant"].copy(), "to_s": s, "u": 0.0,
                                                   "timed": True}
                        settle_i = (settle_i + k + 1) % 4
                        break
            res = {}
            for leg, ((lx, ly), ph, front) in LEGS.items():
                st = self.feet[leg]
                c_old = (old_phase + ph) % 1.0
                c = (self.phase + ph) % 1.0
                crossed_lift = moving and c_old < DUTY <= c
                if st["swing"] is None and crossed_lift:
                    s_td = s + direction * ((1 - DUTY) * STRIDE + DUTY * STRIDE / 2)
                    s_td = min(s_td, getattr(path, "cap", 1e9))   # no pisar más allá del destino
                    st["swing"] = {"from": st["plant"].copy(), "to_s": s_td, "u": 0.0, "timed": False}
                if st["swing"] is not None:
                    sw = st["swing"]
                    if moving and not sw["timed"]:
                        u = (c - DUTY) / (1 - DUTY) if c >= DUTY else 1.0
                    else:
                        u = sw["u"] + 1.0 / (0.2 * FPS)
                        if not moving:
                            sw["to_s"] = s
                    u = min(max(u, sw["u"]), 1.0)
                    sw["u"] = u
                    target = self.neutral(path, sw["to_s"], leg)
                    pos = sw["from"] + (target - sw["from"]) * smooth(u)
                    amp = (0.034 if front else 0.028)
                    if sw["timed"]:
                        amp *= 0.6
                    lift = math.sin(math.pi * u) * amp
                    if u >= 1.0:
                        st["plant"] = target
                        st["swing"] = None
                    res[leg] = (pos, lift, u)
                else:
                    res[leg] = (st["plant"].copy(), 0.0, 0.0)
            out[f] = {"feet": res, "phase": self.phase, "moving": moving}
        return out


# ------------------------------------------------------------------ croquetas (física analítica)
def simulate_kibble(p0, v0, w0, surface, n_frames, sub=8, rest=0.32, fric=0.55):
    """Integra una croqueta que cae y rebota. surface(x, y) -> altura del suelo.
    Devuelve lista de (pos, rot_euler) por fotograma."""
    p = np.array(p0, float)
    v = np.array(v0, float)
    w = np.array(w0, float)
    rot = np.zeros(3)
    g = -9.81
    out = []
    dt = 1.0 / FPS / sub
    resting = False
    for i in range(n_frames):
        for _ in range(sub):
            if resting:
                break
            v[2] += g * dt
            p += v * dt
            rot += w * dt
            zs = surface(p[0], p[1]) + 0.0039
            if p[2] < zs:
                p[2] = zs
                if abs(v[2]) < 0.15:
                    v[:] = 0
                    w *= 0
                    resting = True
                else:
                    v[2] = -v[2] * rest
                    v[0] *= fric
                    v[1] *= fric
                    w *= 0.5
        if resting:
            # al reposar, girar hacia plano
            rot[0] *= 0.7
            rot[1] *= 0.7
        out.append((p.copy(), rot.copy()))
    return out
