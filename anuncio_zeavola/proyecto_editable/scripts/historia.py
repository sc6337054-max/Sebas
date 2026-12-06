"""Historia del anuncio (600 fotogramas, 30 fps) y su puesta en escena en Blender.

Variantes de render:
  "principal"  - la historia completa.
  "antes"      - panel izquierdo de la comparación (14-15 s): comedero sin alfombrilla, suelo con restos.
"""
import math
import random

import bpy
import numpy as np
from mathutils import Vector, Matrix, Euler

import escena as E
import gato as G
import mano as M
from animacion import (Path, GaitSim, simulate_kibble, keys, smooth, smoother, lerp, vlerp, noise1, FPS, LEGS)

# ------------------------------------------------------------------ constantes de la historia
EAT_ROOT = (0.39, 0.0)
BOWL_FOOD_R = (0.125, 0.0)        # centro de la comida del comedero derecho
F_WALK0, F_ARRIVE = 236, 292      # entrada del gato
F_BACK0, F_BACK1 = 462, 478       # retrocede
F_LEAVE0 = 478                    # se marcha hacia el fondo
F_BOWLS_GONE = 103                # tras el barrido: suelo despejado
F_MAT_DOWN = 139
F_BOWL_L_DOWN, F_BOWL_R_DOWN = 161, 166

SCATTER = [(0.02, -0.125), (-0.055, -0.15), (0.205, -0.135), (0.262, -0.095), (-0.205, -0.11),
           (0.09, -0.205), (-0.125, -0.19), (0.315, -0.06), (-0.245, 0.045), (0.175, -0.25),
           (-0.015, -0.235), (0.045, 0.118), (-0.09, 0.105), (0.23, 0.09)]
PICK_IDX = 1          # croqueta que recoge la mano


def ease_walk(f, f0, f1, length, v=0.7):
    """Distancia recorrida: velocidad constante y frenada final suave hasta 'length' en f1."""
    T = (f1 - f0) / FPS
    Td = max(2 * (T - length / v), 0.05)
    Td = min(Td, T)
    v = length / (T - Td / 2)
    t = min(max((f - f0) / FPS, 0), T)
    t1 = T - Td
    if t <= t1:
        return v * t
    u = t - t1
    return v * t1 + v * u - 0.5 * (v / Td) * u * u


# ------------------------------------------------------------------ trayectorias del gato
PATH_IN = Path(Path.line((1.55, 0.03), EAT_ROOT, 120))
PATH_IN.cap = PATH_IN.length
_back = 0.08
_p0 = (EAT_ROOT[0] + _back, EAT_ROOT[1])
_pts = Path.arc((_p0[0], 0.15), 0.15, -math.pi / 2, -math.radians(240), 120)
_end = _pts[-1]
_pts += Path.line(_end, (_end[0] + 2.4 * 0.906, _end[1] + 2.4 * 0.423), 120)[1:]
PATH_OUT = Path(_pts)


def cat_path_s(f):
    """(path, s) del gato en la historia principal."""
    if f < F_BACK0:
        return PATH_IN, ease_walk(f, F_WALK0, F_ARRIVE, PATH_IN.length)
    if f < F_LEAVE0:
        u = smoother((f - F_BACK0) / (F_BACK1 - F_BACK0))
        return PATH_IN, PATH_IN.length - _back * u
    # marcharse: acelera suavemente
    t = (f - F_LEAVE0) / FPS
    acc = 1.2
    vmax = 0.55
    ta = vmax / acc
    s = 0.5 * acc * t * t if t < ta else 0.5 * acc * ta * ta + vmax * (t - ta)
    return PATH_OUT, s


# ------------------------------------------------------------------ comportamiento
BLINKS = [17, 98, 171, 268, 331, 389, 446, 503, 561]


def blink(f):
    v = 0.0
    for b in BLINKS:
        d = f - b
        if -2 <= d <= 4:
            v = max(v, 1 - abs(d - 0.5) / 3.0 if d < 1 else 1 - (d - 1) / 3.5)
    return max(0.0, min(1.0, v))


def eat_target(f, floor_z):
    t = f / FPS
    bob = 0.008 * (0.5 + 0.5 * math.sin(2 * math.pi * 1.15 * t))
    lat = 0.010 * noise1(t * 0.9, 3.0)
    fw = 0.008 * noise1(t * 0.7, 1.0)
    return (BOWL_FOOD_R[0] + fw, BOWL_FOOD_R[1] + lat, floor_z + 0.040 + bob)


def chew(f, active=1.0):
    t = f / FPS
    burst = 0.5 + 0.5 * math.sin(2 * math.pi * 0.42 * t)
    return active * (0.07 + 0.09 * burst) * (0.5 + 0.5 * math.sin(2 * math.pi * 3.3 * t))


class CatDirector:
    """Calcula el estado completo del gato por fotograma (historia principal y 'antes')."""

    def __init__(self):
        frames = list(range(F_WALK0 - 1, 600))
        self.walk = GaitSim().run(frames, lambda f: cat_path_s(f)[0], lambda f: cat_path_s(f)[1])
        self.eat_still = GaitSim().run([0, 1], lambda f: PATH_IN, lambda f: PATH_IN.length)

    def visible(self, f):
        if f >= F_LEAVE0:
            p, s = cat_path_s(f)
            return p.pos(s)[0] < 1.9
        return f < 96 or f >= F_WALK0

    def state(self, f):
        t = f / FPS
        st = {}
        before = f < 120
        floor_z = 0.0 if before else E.MAT_GROSOR
        if before:
            path, s = PATH_IN, PATH_IN.length
            feet = self.eat_still[1]["feet"]
            phase, moving = 0.0, False
        elif f < F_WALK0:
            path, s = PATH_IN, 0.0
            feet = self.walk[F_WALK0 - 1]["feet"]
            phase, moving = 0.0, False
        else:
            path, s = cat_path_s(f)
            w = self.walk[f]
            feet, phase, moving = w["feet"], w["phase"], w["moving"]
        p = path.pos(s)
        h = path.heading(s)
        st["root"] = (p[0], p[1], h)
        st["h_hips"] = path.heading(s - 0.15) - h
        st["h_chest"] = path.heading(s + 0.13) - h
        st["feet"] = feet
        st["floor_z"] = floor_z
        st["phase"] = phase
        # ---- grado de "comer" (0 caminando, 1 comiendo)
        if before:
            eat = 1.0
        else:
            eat = keys(f, [(283, 0.0), (300, 1.0), (452, 1.0), (468, 0.0)])
        st["eat"] = eat
        walk_amt = 1.0 - eat
        # ---- objetivo de mirada
        ahead = path.pos(s + 0.45)
        walk_look = (ahead[0], ahead[1], 0.25)
        et = eat_target(f, floor_z)
        if before:
            look_hand = (0.08, -0.13, 0.17)
            k = keys(f, [(60, 0.0), (70, 1.0), (84, 1.0), (96, 0.0)])
            look = vlerp(et, look_hand, k)
            if f < 60:
                look = et
        else:
            sniff = (BOWL_FOOD_R[0] + 0.02 + 0.004 * math.sin(t * 40), 0.0, floor_z + 0.075 - 0.02 * smooth((f - 283) / 17)
                     + 0.003 * math.sin(t * 37))
            look = walk_look
            if 276 <= f < 300:
                look = vlerp(walk_look, sniff, smooth((f - 276) / 12))
            if 296 <= f < 455:
                look = vlerp(sniff, et, smooth((f - 296) / 8)) if f < 304 else et
            if 452 <= f < 478:
                up = (0.16, -0.20, 0.235)
                look = vlerp(et, up, smooth((f - 452) / 10))
            if f >= 478:
                up = (0.16, -0.20, 0.235)
                look = vlerp(up, walk_look, smooth((f - 478) / 12))
        st["look"] = look
        # ---- mandíbula
        chewing = eat if (before or 302 <= f < 452) else 0.0
        if before and 64 <= f < 92:
            chewing *= 0.4
        st["jaw"] = chew(f, chewing)
        # ---- postura
        st["crouch"] = eat
        st["bob"] = walk_amt * 0.0035 * math.sin(4 * math.pi * phase) if moving else 0.0
        st["sway"] = walk_amt * 0.045 * math.sin(2 * math.pi * phase) if moving else 0.0
        # ---- cola
        tail_up = walk_amt
        st["tail_up"] = tail_up
        st["tail_sway"] = 0.16 * math.sin(2 * math.pi * 0.55 * t) + 0.06 * noise1(t, 5)
        st["tail_flick"] = 0.25 * math.sin(2 * math.pi * 1.3 * t) * (0.5 + 0.5 * math.sin(t * 1.1))
        # ---- orejas: movimientos independientes + reacción a sonidos
        eL = 0.10 * noise1(t * 1.3, 0.3)
        eR = 0.10 * noise1(t * 1.1, 2.2)
        react = 0.0
        if before:
            react = keys(f, [(58, 0.0), (64, 1.0), (88, 1.0), (98, 0.0)])          # mano
        else:
            react = keys(f, [(136, 0.0), (140, 1.0), (150, 0.0)]) + keys(f, [(452, 0.0), (458, 1.0), (476, 0.0)])
        # twitch rápido
        tw = 0.0
        for ft in (40, 312, 340, 410):
            d = f - ft
            if 0 <= d < 8:
                tw = math.sin(d / 8 * math.pi) * 0.45
        st["ear_L"] = (eL - react * 0.35, eL * 0.5 + react * 0.4 + tw)
        st["ear_R"] = (eR + tw * 0.4, -eR * 0.5)
        st["blink"] = blink(f)
        st["breath"] = 0.5 + 0.5 * math.sin(2 * math.pi * 0.55 * t)
        return st


# ------------------------------------------------------------------ aplicar estado al rig
def _R(h):
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, -s], [s, c]])


def apply_cat(cat, st):
    rig = cat.rig
    x, y, h = st["root"]
    fz = st["floor_z"]
    crouch = st["crouch"]
    rig.location = (x, y, fz - 0.020 * crouch + st["bob"])
    rig.rotation_euler = (0, 0, h)
    pb = rig.pose.bones
    # columna
    pb["cadera"].rotation_euler = (0.03 * crouch, 0, st["h_hips"] + st["sway"] * 0.5)
    pb["lumbar"].rotation_euler = (-0.05 * crouch, 0, -st["h_hips"] - st["sway"] * 0.5)
    pb["pecho"].rotation_euler = (-0.26 * crouch, st["sway"] * 0.3, st["h_chest"])
    # mandíbula (negativo = abrir)
    pb["mandibula"].rotation_euler = (-st["jaw"], 0, 0)
    # orejas
    for s in "LR":
        a, b = st["ear_" + s]
        # con la cabeza hacia el comedero el gato echa las orejas hacia atrás (quedan erguidas)
        pb["oreja_" + s].rotation_euler = (a, b, 1.45 * st["eat"])
    # cola: de baja y curvada (comiendo) a alzada en interrogación (caminando)
    up = st["tail_up"]
    for i in range(8):
        k = i / 7
        base_pitch = lerp(-0.18, 0.95, up) if i == 0 else 0.0
        curve = lerp(0.06, -0.10 + 0.32 * k * k, up)
        sway = st["tail_sway"] * (0.4 + 0.6 * k) * 0.35
        flick = st["tail_flick"] * (k ** 2) * 0.5
        pb[f"cola{i}"].rotation_euler = (base_pitch + curve, 0, sway + flick)
    # mirada
    cat.look.location = st["look"]
    # patas
    R = _R(h)
    T = cat.targets
    for leg, (pos, lift, u) in st["feet"].items():
        side = "L" if leg[0] == "L" else "R"
        front = leg[1] == "F"
        c3 = np.array([pos[0], pos[1], fz])

        def W(off, extra=(0, 0, 0)):
            o = R @ np.array([off[0], off[1]])
            return Vector((c3[0] + o[0] + extra[0], c3[1] + o[1] + extra[1], c3[2] + off[2] + extra[2] + lift))

        flex = math.sin(math.pi * u) if lift > 0 else 0.0
        if front:
            T["muneca_" + side].location = W((-0.013, 0, 0.032))
            b = 1.1 * flex
            tx, tz = 0.035 * math.cos(b) + (-0.024) * math.sin(b), -0.035 * math.sin(b) + (-0.024) * math.cos(b)
            T["dedos_d_" + side].location = W((-0.013 + tx, 0, 0.032 + tz))
        else:
            T["corvejon_" + side].location = W((-0.036, 0, 0.062), (0, 0, 0.012 * flex))
            T["tobillo_" + side].location = W((-0.016, 0, 0.018))
            b = 0.9 * flex
            tx, tz = 0.038 * math.cos(b) + (-0.01) * math.sin(b), -0.038 * math.sin(b) + (-0.01) * math.cos(b)
            T["dedos_t_" + side].location = W((-0.016 + tx, 0, 0.018 + tz))
    # párpados (abierto -60°, cerrado +28°)
    for lid, sg in zip(cat.lids, (1, -1)):
        lid.rotation_euler = Euler((0, math.radians(lerp(-60, 28, st["blink"])), math.radians(14) * sg))
    cat.breath.value = st["breath"]


# ------------------------------------------------------------------ cámara
def cam_shot(f):
    """Devuelve (ojo, objetivo, lente, f/stop, roll, plano)."""
    if f < 30:          # 0-1 primer plano del gato comiendo, sigue la croqueta
        u = smooth((f - 4) / 20)
        eye = vlerp((-0.24, -0.40, 0.15), (-0.24, -0.47, 0.17), u)
        tgt = vlerp((0.14, -0.05, 0.065), (0.13, -0.15, 0.025), u)
        return eye, tgt, 35, 5.6, 0, "S1"
    if f < 60:          # 1-2 la cámara retrocede
        u = smoother((f - 30) / 30)
        eye = vlerp((-0.24, -0.47, 0.17), (0.02, -0.80, 0.33), u)
        tgt = vlerp((0.13, -0.15, 0.025), (0.10, -0.03, 0.05), u)
        return eye, tgt, 35, lerp(5.6, 4.0, u), 0, "S2"
    if f < 90:          # 2-3 mano recoge croquetas
        u = (f - 60) / 30
        eye = vlerp((0.02, -0.62, 0.27), (-0.01, -0.58, 0.25), u)
        tgt = vlerp((0.04, -0.12, 0.04), (0.0, -0.13, 0.05), u)
        return eye, tgt, 35, 3.5, 0, "S3"
    if f < 120:         # 3-4 barrido rápido siguiendo la mano
        u = (f - 90) / 30
        pan = smooth(min(u / 0.45, 1.0))
        ang = math.radians(lerp(0, 95, pan))
        if f < F_BOWLS_GONE:
            eye = (-0.01, -0.58, 0.25)
            d = Vector((0.01, 0.45, -0.20))
            d.rotate(Euler((0, 0, ang)))
            tgt = tuple(Vector(eye) + d)
        else:
            # aterriza sobre el suelo despejado (mismo lugar), ligera deriva
            v = smooth((f - F_BOWLS_GONE) / 17)
            eye = vlerp((-0.55, -0.42, 0.30), (-0.05, -0.62, 0.22), smooth(min((f - F_BOWLS_GONE) / 10, 1)))
            tgt = (0.0, -0.02, 0.0)
        return eye, tgt, 35, 3.5, 0, "S4"
    if f < 150:         # 4-5 la mano coloca la alfombrilla (perspectiva baja)
        u = (f - 120) / 30
        eye = vlerp((-0.02, -0.80, 0.31), (0.0, -0.72, 0.25), smooth(u))
        tgt = vlerp((0.0, -0.03, 0.06), (0.0, -0.02, 0.025), smooth(u))
        return eye, tgt, 35, 3.2, 0, "S5"
    if f < 180:         # 5-6 vista cenital, se colocan los comederos
        u = (f - 150) / 30
        eye = (0.0, -0.005, lerp(1.08, 1.02, u))
        return eye, (0, 0, 0), 35, 8.0, 0, "S6"
    if f < 210:         # 6-7 desplazamiento lateral sobre los cuadros
        u = smooth((f - 180) / 30)
        x = lerp(-0.24, 0.20, u)
        eye = (x, -0.34, 0.12)
        tgt = (x + 0.04, -0.02, 0.0)
        return eye, tgt, 50, 2.0, 0, "S7"
    if f < 240:         # 7-8 alfombrilla completa con comederos
        u = smooth((f - 210) / 30)
        eye = vlerp((0.0, -0.80, 0.46), (0.0, -0.72, 0.42), u)
        return eye, (0.0, 0.0, 0.02), 35, 4.5, 0, "S8"
    if f < 270:         # 8-9 el gato entra desde la derecha; la cámara lo acompaña
        p, s = cat_path_s(f)
        cx = p.pos(s)[0] - 0.06
        eye = (cx - 0.04, -0.98, 0.19)
        tgt = (cx, 0.0, 0.13)
        return eye, tgt, 35, 3.5, 0, "S9"
    if f < 300:         # 9-10 se acerca, baja la cabeza y olfatea
        u = smooth((f - 270) / 30)
        eye = vlerp((0.10, -0.80, 0.20), (-0.17, -0.40, 0.16), u)
        tgt = vlerp((0.33, 0.0, 0.12), (0.15, 0.0, 0.07), u)
        return eye, tgt, lerp(38, 46, u), 3.2, 0, "S10"
    if f < 330:         # 10-11 demostración: croqueta cae sobre la alfombrilla
        u = smooth((f - 300) / 30)
        eye = vlerp((0.36, -0.52, 0.17), (0.33, -0.50, 0.15), u)
        tgt = vlerp((0.18, -0.08, 0.04), (0.17, -0.10, 0.02), u)
        return eye, tgt, 35, 3.5, 0, "S11"
    if f < 360:         # 11-12 primer plano de croquetas sobre la alfombrilla
        u = smooth((f - 330) / 30)
        eye = vlerp((0.25, -0.29, 0.065), (0.235, -0.275, 0.058), u)
        tgt = vlerp((0.165, -0.115, 0.008), (0.16, -0.11, 0.010), u)
        return eye, tgt, 50, 2.0, 0, "S12"
    if f < 390:         # 12-13 movimiento semicircular alrededor del producto
        u = smoother((f - 360) / 30)
        a = math.radians(lerp(232, 318, u))
        r = 0.80
        eye = (0.06 + r * math.cos(a), r * math.sin(a), lerp(0.30, 0.36, u))
        return eye, (0.08, 0.0, 0.05), 35, 4.0, 0, "S13"
    if f < 420:         # 13-14 vista superior del conjunto
        u = smooth((f - 390) / 30)
        eye = (0.22, 0.0, lerp(1.32, 1.26, u))
        return eye, (0.22, 0.0001, 0), 35, 8.0, math.radians(90) + 0.05 * u, "S14"
    if f < 510:         # 14-17 comparación y resultado (cámara "después")
        u = smooth((f - 420) / 90)
        eye = vlerp((0.17, -0.66, 0.30), (0.10, -0.62, 0.22), u)
        tgt = vlerp((0.17, -0.02, 0.06), (0.12, 0.08, 0.07), u)
        if f >= 480:
            v = smooth((f - 480) / 30)
            eye = vlerp(eye, (-0.28, -0.56, 0.15), v)
            tgt = vlerp(tgt, (0.30, 0.42, 0.08), v)
        return eye, tgt, 35, lerp(4.0, 5.0, u), 0, "S15-17"
    if f < 540:         # 17-18 producto a 45 grados
        u = smooth((f - 510) / 30)
        a = math.radians(225)
        r = lerp(0.70, 0.66, u)
        eye = (r * math.cos(a), r * math.sin(a), 0.40)
        return eye, (0.0, 0.0, 0.02), 35, 4.5, 0, "S18"
    # 18-20 acercamiento suave
    u = smoother((f - 540) / 60)
    a = math.radians(225)
    r = lerp(0.66, 0.50, u)
    eye = (r * math.cos(a), r * math.sin(a), lerp(0.40, 0.31, u))
    return eye, (0.0, 0.0, 0.015), 35, 4.0, 0, "S19-20"


def cam_antes(f):
    """Cámara del panel 'antes' (misma óptica que el 'después' a 14 s)."""
    u = smooth((f - 420) / 90)
    eye = vlerp((0.14, -0.66, 0.30), (0.135, -0.64, 0.28), u)
    return eye, (0.14, -0.04, 0.03), 35, 4.0, 0, "antes"


# ------------------------------------------------------------------ manos
def hand_matrix(hand, pinch_world, fingers_dir, up_dir, local_pinch):
    F = Vector(fingers_dir).normalized()
    U = Vector(up_dir)
    U = (U - F * U.dot(F)).normalized()
    Y = U.cross(F)
    R = Matrix((F, Y, U)).transposed()
    S = Vector(hand.scale)
    lp = Vector((local_pinch[0] * S.x, local_pinch[1] * S.y, local_pinch[2] * S.z))
    hand.rotation_euler = R.to_euler()
    hand.location = Vector(pinch_world) - R @ lp


def _dirpitch(az_deg, pitch_deg):
    a, p = math.radians(az_deg), math.radians(pitch_deg)
    return (math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), math.sin(p))


# ------------------------------------------------------------------ escena completa
class Escena:
    def __init__(self, hair=True, variant="principal"):
        self.variant = variant
        self.sc = E.reset()
        E.build_room()
        self.mat = E.build_alfombrilla()
        steel = E.mat_acero()
        self.proto = E.build_kibble_proto()
        self.bowls = []
        for i, x in enumerate(E.BOWL_X):
            b = E.build_bowl(f"Comedero_{'IZQ' if i == 0 else 'DER'}", steel)
            E.fill_bowl(self.proto, b, i, n=95)
            self.bowls.append(b)
        rnd = random.Random(11)
        self.scatter = []
        for i, (x, y) in enumerate(SCATTER):
            k = E.kibble_instance(self.proto, f"Croqueta_suelo_{i}", (x, y, 0.0039),
                                  (rnd.uniform(-0.3, 0.3), rnd.uniform(-0.3, 0.3), rnd.uniform(0, 6.28)))
            self.scatter.append(k)
        # croquetas que caen (física precalculada)
        floor = lambda x, y: 0.0

        def matsurf(x, y):
            return E.MAT_GROSOR if (abs(x) < E.MAT_LARGO / 2 and abs(y) < E.MAT_ANCHO / 2) else 0.0
        self.k_fall = [
            # (fotograma inicial, trayectoria, objeto)
            (3, simulate_kibble((0.128, -0.072, 0.058), (0.06, -0.42, 0.32), (9, 14, 4), floor, 120)),
            (309, simulate_kibble((0.14, -0.07, 0.062), (0.12, -0.38, 0.30), (11, -8, 6), matsurf, 300)),
            (337, simulate_kibble((0.115, -0.075, 0.060), (-0.02, -0.33, 0.26), (-7, 12, 3), matsurf, 270)),
        ]
        self.k_fall_obs = [E.kibble_instance(self.proto, f"Croqueta_cae_{i}", (0, 0, -1)) for i in range(3)]
        # manos
        self.hand_r = M.build_hand("Mano_derecha", "pinza")
        self.hand_bl = M.build_hand("Mano_izq_comedero", "agarre", left=True)
        self.hand_br = M.build_hand("Mano_der_comedero", "agarre")
        # gato
        self.cat = G.Gato(hair=hair) if variant == "principal" else None
        self.director = CatDirector() if self.cat else None
        E.lights()
        self.cam = E.camera()

    # --------------------------------------------------------------
    def _vis(self, ob, v):
        ob.hide_render = not v
        ob.hide_viewport = not v
        for c in ob.children:
            c.hide_render = not v
            c.hide_viewport = not v

    def set_frame(self, f):
        sc = self.sc
        sc.frame_current = f
        antes = self.variant == "antes"
        before = (f < F_BOWLS_GONE) or antes
        # ---------------- alfombrilla
        if antes or f < 120:
            self._vis(self.mat, False)
        else:
            self._vis(self.mat, True)
            u = (f - 120) / (F_MAT_DOWN - 120)
            if f < F_MAT_DOWN:
                e = 1 - (1 - min(max(u, 0), 1)) ** 2.2
                self.mat.location = (lerp(0.03, 0.0, e), lerp(-0.05, 0.0, e), lerp(0.19, 0.0, e))
                self.mat.rotation_euler = (lerp(0.20, 0.0, e), lerp(-0.10, 0.0, e), lerp(0.08, 0.0, e))
            else:
                d = (f - F_MAT_DOWN) / FPS
                wob = math.exp(-d * 9) * math.sin(d * 45) * 0.006
                self.mat.location = (0, 0, 0)
                self.mat.rotation_euler = (wob, -wob * 0.5, 0)
        # ---------------- comederos
        for i, b in enumerate(self.bowls):
            bx = E.BOWL_X[i]
            if before:
                self._vis(b, True)
                b.location = (bx, 0, 0)
                b.rotation_euler = (0, 0, 0)
            elif f < 150:
                self._vis(b, False)
            else:
                self._vis(b, True)
                fd = F_BOWL_L_DOWN if i == 0 else F_BOWL_R_DOWN
                f0 = fd - 11
                u = min(max((f - f0) / (fd - f0), 0), 1)
                e = 1 - (1 - u) ** 2
                b.location = (bx, lerp(-0.06, 0.0, e), lerp(0.15, E.MAT_GROSOR, e))
                b.rotation_euler = (lerp(0.12, 0.0, e), 0, 0)
        # ---------------- croquetas en el suelo (desorden)
        for i, k in enumerate(self.scatter):
            vis = before
            if not antes and i == PICK_IDX and f >= 75:
                vis = False      # la mano se la lleva (se dibuja en la mano)
            self._vis(k, vis)
        # croqueta recogida por la mano
        # ---------------- croquetas que caen
        for (f0, traj), ob in zip(self.k_fall, self.k_fall_obs):
            idx = f - f0
            active = idx >= 0 and not antes
            if f0 < 100:
                active = active and f < F_BOWLS_GONE
            if antes and f0 < 100:
                active, idx = True, len(traj) - 1   # en el panel "antes" ya está en el suelo
            self._vis(ob, active)
            if active:
                p, r = traj[min(idx, len(traj) - 1)]
                ob.location = tuple(p)
                ob.rotation_euler = tuple(r)
        # ---------------- manos
        self._hands(f, antes)
        # ---------------- gato
        if self.cat:
            vis = self.director.visible(f)
            st = self.director.state(f)
            for ob in [self.cat.rig, self.cat.body, self.cat.nose] + self.cat.eyes + self.cat.lids + self.cat.ears:
                ob.hide_render = not vis
            boca = bpy.data.objects.get(self.cat.name + "_boca")
            if boca:
                boca.hide_render = not vis
            apply_cat(self.cat, st)
        # ---------------- cámara
        eye, tgt, lens, fstop, roll, shot = cam_antes(f) if antes else cam_shot(f)
        self.cam.data.lens = lens
        self.cam.data.dof.aperture_fstop = fstop
        E.look_at(self.cam, eye, tgt, roll)
        bpy.context.view_layer.update()
        return shot

    def _hands(self, f, antes):
        hr, hl, hb = self.hand_r, self.hand_bl, self.hand_br
        for h in (hr, hl, hb):
            self._vis(h, False)
        if antes:
            return
        pinch_local = [(a + b) / 2 for a, b in zip(hr["punta_indice"], hr["punta_pulgar"])]
        if 58 <= f < 104:
            # recoger croqueta del suelo
            kx, ky = SCATTER[PICK_IDX]
            grab = (kx, ky, 0.006)
            start = (kx - 0.12, ky - 0.30, 0.20)
            lift = (kx - 0.10, ky - 0.18, 0.20)
            away = (kx - 0.60, ky - 0.25, 0.32)
            p = keys(f, [(58, start), (72, grab), (76, grab), (90, lift), (104, away)])
            pitch = keys(f, [(58, -20.0), (72, -42.0), (76, -42.0), (90, -15.0)])
            hr.hide_render = False
            hr.hide_viewport = False
            for c in hr.children:
                c.hide_render = False
            hand_matrix(hr, p, _dirpitch(72, pitch), (0, 0, 1), pinch_local)
            # croqueta en la pinza
            if f >= 75:
                k = self.scatter[PICK_IDX]
                self._vis(k, True)
                k.location = Vector(p) + Vector((0, 0, -0.001))
        elif 118 <= f < 152:
            # sujetar la alfombrilla por el borde delantero
            edge_local = Vector((E.MAT_LARGO / 2 - 0.014, -0.02, E.MAT_GROSOR + 0.002))
            mw = self.mat.matrix_world
            if f <= F_MAT_DOWN + 2:
                p = mw @ edge_local
            else:
                p0 = Vector((E.MAT_LARGO / 2 - 0.014, -0.02, E.MAT_GROSOR + 0.002))
                v = smooth((f - F_MAT_DOWN - 2) / 10)
                p = p0 + Vector((0.32 * v, -0.10 * v, 0.20 * v))
            if f < 120:
                p = mw @ edge_local
            hr.hide_render = False
            for c in hr.children:
                c.hide_render = False
            hand_matrix(hr, tuple(p), _dirpitch(172, -30), (0, 0, 1), pinch_local)
        elif 150 <= f < 182:
            for i, h in enumerate((hl, hb)):
                b = self.bowls[i]
                fd = F_BOWL_L_DOWN if i == 0 else F_BOWL_R_DOWN
                rim = b.matrix_world @ Vector((0, -0.079, 0.051))
                if f > fd + 1:
                    v = smooth((f - fd - 1) / 12)
                    rim = Vector((b.location.x, -0.079, 0.051 + E.MAT_GROSOR)) + Vector((0, -0.25 * v, 0.25 * v))
                loc_pinch = [(a + c) / 2 for a, c in zip(h["punta_indice"], h["punta_pulgar"])]
                h.hide_render = False
                for c in h.children:
                    c.hide_render = False
                hand_matrix(h, tuple(rim), _dirpitch(90, -48), (0, 0, 1), loc_pinch)
