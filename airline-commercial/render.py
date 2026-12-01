"""30s vertical (9:16) cinematic airline spot, rendered entirely in code.

    python3 render.py stills 2.3 8.2 ...   -> build/still_XX.png for review
    python3 render.py video                -> build/airline_commercial_30s.mp4

Scenes (all cuts on the 120 BPM grid of audio.py):
  0-6   runway push-in       "EVERY JOURNEY BEGINS HERE."
  6-13  neon blueprint       "ENGINEERED TO FLY."
  13-20 gate dolly           "READY FOR TAKEOFF."
  20-27 cockpit, bass drop   "ABOVE IT ALL."
  27-30 gold logo            "FLY BEYOND."
"""
import math
import os
import subprocess
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
A = lambda *p: os.path.join(HERE, 'assets', *p)
BUILD = os.path.join(HERE, 'build')
W, H = 1080, 1920
FPS = 30
DUR = 30.0
BEAT = 0.5
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


# ------------------------------------------------------------------ helpers
def load(name):
    im = cv2.imread(A('images', name + '.jpg'), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(im[:, :, ::-1]).astype(np.float32) / 255.0


def sstep(e0, e1, x):
    x = np.clip((np.asarray(x, np.float32) - e0) / (e1 - e0), 0, 1)
    return x * x * (3 - 2 * x)


def ss(e0, e1, x):
    x = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return x * x * (3 - 2 * x)


EASE = {
    'lin': lambda u: u,
    'io': lambda u: u * u * (3 - 2 * u),
    'io5': lambda u: u ** 3 * (u * (6 * u - 15) + 10),
    'out': lambda u: 1 - (1 - u) ** 3,
    'outx': lambda u: 1 - 2 ** (-10 * u) if u < 1 else 1.0,
    'in': lambda u: u ** 3,
    'inx': lambda u: 0 if u <= 0 else 2 ** (10 * (u - 1)) - 2 ** -10 * (1 - u),
}


def kf(t, keys):
    """keys: [(t, (cx, cy, s)), (t, (cx, cy, s), ease), ...]; scale interpolated in log space."""
    if t <= keys[0][0]:
        return keys[0][1]
    for a, b in zip(keys, keys[1:]):
        if t <= b[0]:
            u = (t - a[0]) / (b[0] - a[0])
            u = EASE[b[2] if len(b) > 2 else 'io'](u)
            (x0, y0, s0), (x1, y1, s1) = a[1], b[1]
            return (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u,
                    math.exp(math.log(s0) + (math.log(s1) - math.log(s0)) * u))
    return keys[-1][1]


def cam_M(cx, cy, s, rot=0.0, ox=0.0, oy=0.0, k=1.0):
    c, sn = math.cos(rot) * s * k, math.sin(rot) * s * k
    return np.float32([[c, -sn, (W / 2 + ox) * k - (c * cx - sn * cy)],
                       [sn, c, (H / 2 + oy) * k - (sn * cx + c * cy)]])


def warp(img, cam, k=1.0, interp=cv2.INTER_CUBIC):
    M = cam_M(*cam, k=k) if len(cam) == 3 else cam_M(*cam[:3], rot=cam[3], k=k)
    return cv2.warpAffine(img, M, (int(W * k), int(H * k)), flags=interp,
                          borderMode=cv2.BORDER_REFLECT)


def to_out(p, cam):
    cx, cy, s = cam[:3]
    return W / 2 + (p[0] - cx) * s, H / 2 + (p[1] - cy) * s


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def qblur(x, sigma, q=4):
    """Cheap wide blur at 1/q resolution."""
    h, w = x.shape[:2]
    small = cv2.resize(x, (w // q, h // q), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / q)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def glow_dot(img, x, y, r, color, amp):
    """Additive soft radial glow, computed only in its bounding box."""
    if amp <= 0.002:
        return
    R = int(r * 3.2)
    x0, x1 = max(0, int(x - R)), min(W, int(x + R))
    y0, y1 = max(0, int(y - R)), min(H, int(y + R))
    if x0 >= x1 or y0 >= y1:
        return
    d2 = (XX[y0:y1, x0:x1] - x) ** 2 + (YY[y0:y1, x0:x1] - y) ** 2
    g = np.exp(-d2 / (2 * r * r)) * amp
    img[y0:y1, x0:x1] += g[..., None] * np.float32(color)


def anamorphic(img, x, y, amp, length=900, thick=5, color=(0.45, 0.65, 1.0),
               core=(1.0, 0.75, 0.45), core_r=60, ghosts=True):
    """Horizontal anamorphic streak + hot core + ghost orbs mirrored through frame centre."""
    if amp <= 0.003:
        return
    gy = np.exp(-((np.arange(H, dtype=np.float32) - y) / thick) ** 2)
    gy2 = np.exp(-((np.arange(H, dtype=np.float32) - y) / (thick * 6)) ** 2) * 0.25
    gx = np.exp(-np.abs(np.arange(W, dtype=np.float32) - x) / length)
    streak = ((gy + gy2)[:, None] * gx[None, :]) * amp
    img += streak[..., None] * np.float32(color)
    glow_dot(img, x, y, core_r, core, amp * 0.9)
    glow_dot(img, x, y, core_r * 3.5, core, amp * 0.25)
    if ghosts:
        vx, vy = W / 2 - x, H / 2 - y
        for f, rr, col in [(0.5, 26, (0.3, 0.5, 1.0)), (1.25, 48, (1.0, 0.35, 0.6)),
                           (1.6, 18, (1.0, 0.7, 0.3)), (2.0, 80, (0.35, 0.9, 0.8))]:
            glow_dot(img, x + vx * f, y + vy * f, rr, col, amp * 0.1)


def grade(img, sat=1.25, curve=0.35, split=1.0):
    L = img @ LUMA
    img = L[..., None] + (img - L[..., None]) * sat
    img = np.clip(img, 0, 1.6)
    c = np.clip(img, 0, 1)
    img = img + (c * c * (3 - 2 * c) - c) * curve
    L = np.clip(img @ LUMA, 0, 1)[..., None]
    img = img + split * (np.float32([-0.02, 0.0, 0.07]) * (1 - L) ** 3 +
                         np.float32([0.05, 0.015, -0.04]) * L * L +
                         np.float32([0.035, -0.012, 0.02]) * 4 * L * (1 - L))
    return img


VIGNETTE = (1 - 0.5 * (((XX - W / 2) / (W * 0.62)) ** 2 + ((YY - H / 2) / (H * 0.62)) ** 2) ** 1.1)
VIGNETTE = np.clip(VIGNETTE, 0.25, 1)[..., None].astype(np.float32)

_grng = np.random.default_rng(11)
GRAIN = []
for _ in range(6):
    g = _grng.standard_normal((H // 2, W // 2)).astype(np.float32)
    g = cv2.resize(cv2.GaussianBlur(g, (0, 0), 0.6), (W, H), interpolation=cv2.INTER_LINEAR)
    GRAIN.append(g)


def bloom(img, thresh=0.72, amt=0.6):
    small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    b = np.maximum(small - thresh, 0)
    b1 = cv2.GaussianBlur(b, (0, 0), 3)
    b2 = cv2.GaussianBlur(b, (0, 0), 12)
    b = cv2.resize(b1 * 0.6 + b2 * 1.0, (W, H), interpolation=cv2.INTER_LINEAR)
    return img + b * amt


def light_leaks(t, strength):
    if strength <= 0.003:
        return None
    w, h = 108, 192
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lay = np.zeros((h, w, 3), np.float32)
    blobs = [((1.0, 0.42, 0.08), 0.25, 0.9, 0.0, 70),
             ((1.0, 0.15, 0.5), 0.33, 1.3, 2.0, 60),
             ((1.0, 0.72, 0.3), 0.21, 0.7, 4.0, 50),
             ((0.35, 0.25, 1.0), 0.17, 1.1, 1.0, 55)]
    for col, sp, fr, ph, rad in blobs:
        cx = w * (0.5 + 0.75 * math.sin(t * sp * fr + ph))
        cy = h * (0.5 + 0.6 * math.cos(t * sp + ph * 1.7))
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad * rad))
        lay += g[..., None] * np.float32(col)
    edge = np.clip(1.25 - np.minimum(np.minimum(xx, w - xx) / w, np.minimum(yy, h - yy) / h) * 4, 0, 1)
    lay *= (0.35 + 0.65 * edge)[..., None]
    return cv2.resize(lay, (W, H), interpolation=cv2.INTER_LINEAR) * strength


def screen(a, b):
    return 1 - (1 - np.clip(a, 0, 1)) * (1 - np.clip(b, 0, 1))


def chroma_shift(img, dx):
    dx = int(round(dx))
    if dx == 0:
        return img
    out = img.copy()
    out[:, :, 0] = np.roll(img[:, :, 0], dx, 1)
    out[:, :, 2] = np.roll(img[:, :, 2], -dx, 1)
    return out


def glitch(img, amt, seed):
    if amt <= 0.02:
        return img
    r = np.random.default_rng(seed)
    out = chroma_shift(img, 4 + 26 * amt)
    for _ in range(int(3 + 14 * amt)):
        y0 = int(r.integers(0, H - 20))
        hgt = int(r.integers(6, int(30 + 140 * amt)))
        dx = int(r.normal(0, 90 * amt))
        out[y0:y0 + hgt] = np.roll(out[y0:y0 + hgt], dx, 1)
        if r.random() < 0.3 * amt:
            out[y0:y0 + hgt] *= np.float32(r.choice([[1.3, 0.4, 1.2], [0.3, 1.1, 1.4], [1.4, 0.9, 0.3]]))
    if amt > 0.3:
        out[::3] *= 1 - 0.25 * amt
    return out


# ------------------------------------------------------------------ typography
ANTON = A('fonts', 'Anton-Regular.ttf')
CINZEL = A('fonts', 'Cinzel.ttf')
INTER_SB = '/usr/share/fonts/opentype/inter/Inter-SemiBold.otf'
_TXT = {}

GRADS = {
    'white': [(1, 1, 1), (1, 0.97, 0.92), (1, 0.86, 0.7)],
    'gold': [(1.0, 0.93, 0.66), (0.98, 0.76, 0.33), (0.72, 0.45, 0.16)],
    'cyan': [(0.75, 0.97, 1.0), (0.4, 0.85, 1.0), (0.3, 0.7, 1.0)],
}


def text_layer(txt, size, font=ANTON, style='white', tracking=0.02, variation=None):
    key = (txt, size, font, style, tracking, variation)
    if key in _TXT:
        return _TXT[key]
    f = ImageFont.truetype(font, size)
    if variation:
        f.set_variation_by_name(variation)
    asc, desc = f.getmetrics()
    widths = [f.getlength(ch) for ch in txt]
    total = sum(widths) + tracking * size * (len(txt) - 1)
    pad = int(size * 0.35)
    im = Image.new('L', (int(total) + 2 * pad, asc + desc + 2 * pad), 0)
    d = ImageDraw.Draw(im)
    x = pad
    for ch, wch in zip(txt, widths):
        d.text((x, pad), ch, font=f, fill=255)
        x += wch + tracking * size
    a = np.asarray(im, np.float32) / 255.0
    rows = np.where(a.max(1) > 0)[0]
    a = a[max(rows[0] - pad // 2, 0):rows[-1] + pad // 2]
    h = a.shape[0]
    g = GRADS[style]
    u = np.linspace(0, 1, h)[:, None]
    col = np.where(u < 0.5, np.float32(g[0]) + (np.float32(g[1]) - g[0]) * (u * 2),
                   np.float32(g[1]) + (np.float32(g[2]) - g[1]) * (u * 2 - 1)).astype(np.float32)
    rgb = np.repeat(col[:, None, :], a.shape[1], 1)
    _TXT[key] = (np.ascontiguousarray(rgb * a[..., None]), a)
    return _TXT[key]


def blit_text(img, layer, cx, cy, scale=1.0, op=1.0, glow=(1.0, 0.45, 0.15), glow_amt=0.6,
              shadow=0.55, dx=0.0):
    if op <= 0.004:
        return img
    rgb, a = layer
    h, w = a.shape
    M = np.float32([[scale, 0, cx + dx - scale * w / 2], [0, scale, cy - scale * h / 2]])
    # only warp into the bounding box for speed
    bw, bh = w * scale, h * scale
    x0, x1 = int(max(0, cx + dx - bw / 2 - 120)), int(min(W, cx + dx + bw / 2 + 120))
    y0, y1 = int(max(0, cy - bh / 2 - 120)), int(min(H, cy + bh / 2 + 120))
    if x1 <= x0 or y1 <= y0:
        return img
    M[0, 2] -= x0
    M[1, 2] -= y0
    sz = (x1 - x0, y1 - y0)
    aa = cv2.warpAffine(a, M, sz, flags=cv2.INTER_LINEAR) * op
    cc = cv2.warpAffine(rgb, M, sz, flags=cv2.INTER_LINEAR) * op
    reg = img[y0:y1, x0:x1]
    if shadow > 0:
        sh = blur(aa, 14)
        reg *= (1 - shadow * np.clip(sh * 1.4, 0, 1))[..., None]
    if glow_amt > 0:
        gl = blur(aa, 22) * 0.7 + blur(aa, 6) * 0.5
        reg += gl[..., None] * np.float32(glow) * glow_amt
    reg[:] = reg * (1 - aa[..., None]) + cc
    return img


def slam(img, t, t_in, t_out, layer, cx, cy, base=1.0, glow=(1.0, 0.45, 0.15), glow_amt=0.6,
         shadow=0.55, exit='zoom'):
    """Kinetic 'slam-in' (overshoot from big scale + motion trail), hold, then exit."""
    u = t - t_in
    if u < 0 or t > t_out + 0.35:
        return img
    sc = 1 + 1.6 * math.exp(-u / 0.045) - 0.06 * math.exp(-u / 0.12) * math.sin(u * 40)
    op = min(1.0, u / 0.04)
    dx = 0.0
    sc *= 1 + 0.03 * u  # slow creep while holding
    if t > t_out:
        v = (t - t_out) / 0.35
        if exit == 'zoom':
            sc *= 1 + 1.4 * v ** 2
            op *= (1 - v) ** 1.5
        else:  # glitch
            op *= (1 - v) if int(t * 60) % 2 else 0.3 * (1 - v)
            dx = math.sin(t * 177) * 60 * v
    if u < 0.12:  # motion trail ghosts
        for k in (3, 2, 1):
            gs = sc * (1 + 0.18 * k * (1 - u / 0.12))
            blit_text(img, layer, cx, cy, gs * base, op * 0.18 / k, glow, 0, 0)
    return blit_text(img, layer, cx, cy, sc * base, op, glow, glow_amt, shadow, dx)


def band(img, y0, y1, amt):
    """Dark gradient band for text legibility."""
    w = np.clip(1 - np.abs((np.arange(H, dtype=np.float32) - (y0 + y1) / 2) / ((y1 - y0) / 2)), 0, 1) ** 0.8
    img *= (1 - amt * w)[:, None, None]


# ------------------------------------------------------------------ global timing
IMPACTS = [(2.0, 1.0), (2.5, 0.6), (3.0, 0.8), (6.0, 0.7), (8.0, 0.9), (8.5, 0.6),
           (13.0, 0.7), (15.0, 0.9), (15.5, 0.6), (20.0, 1.6), (21.0, 0.9), (21.5, 0.6),
           (27.0, 0.5), (28.0, 0.4)]
DROP_KICKS = [20 + bar * 2 + k * BEAT for bar in range(4) for k in (0, 0.75, 1.5, 2.25, 2.5, 3.5)]
DROP_KICKS = [k for k in DROP_KICKS if k < 27]


def impact_env(t, tau=0.18):
    e = 0.0
    for ti, a in IMPACTS:
        if 0 <= t - ti < 1.2:
            e += a * math.exp(-(t - ti) / tau)
    if 20 <= t < 27:
        for k in DROP_KICKS:
            if 0 <= t - k < 0.5:
                e += 0.35 * math.exp(-(t - k) / 0.1)
    return e


def flash_amt(t):
    f = 0.0
    f += 1.0 * (ss(5.72, 6.0, t) if t < 6 else math.exp(-(t - 6) / 0.12))
    f += 0.55 * (ss(12.92, 13.0, t) if t < 13 else math.exp(-(t - 13) / 0.08))
    f += 1.0 * (ss(19.86, 20.0, t) if t < 20 else math.exp(-(t - 20) / 0.22))
    for ti, a in IMPACTS:
        if 0 <= t - ti < 0.4 and ti not in (6.0, 13.0, 20.0, 27.0):
            f += 0.16 * a * math.exp(-(t - ti) / 0.05)
    return min(f, 1.2) if t < 27 else 0.0


def glitch_amt(t):
    g = 0.0
    if 12.5 <= t < 13.3:
        g = max(g, ss(12.5, 12.95, t) if t < 13 else 1 - ss(13.0, 13.3, t))
        if int(t * 30) % 3 == 0:
            g *= 1.3
    for ti in (6.0, 8.0, 15.0, 21.0, 20.0):
        if 0 <= t - ti < 0.12:
            g = max(g, 0.45 * (1 - (t - ti) / 0.12))
    return min(g, 1.0)


def leak_amt(t):
    base = 0.14
    for tc, a in ((6.0, 0.7), (13.0, 0.5), (20.0, 0.8)):
        base += a * math.exp(-((t - tc) / 0.35) ** 2)
    if t >= 27:
        base = 0.05
    return base


# ================================================================== SCENE 1
IMG1 = load('1_runway')
r1 = np.random.default_rng(1)
SPARKS = []
for i in range(260):
    kind = r1.choice(['spark', 'spark', 'dust'])
    src = r1.choice([0, 1, 2, 3], p=[0.32, 0.32, 0.12, 0.24])
    if src == 0:
        o = (385 + r1.normal(0, 22), 888 + r1.normal(0, 10))
    elif src == 1:
        o = (520 + r1.normal(0, 22), 888 + r1.normal(0, 10))
    elif src == 2:
        o = (452 + r1.normal(0, 10), 840 + r1.normal(0, 8))
    else:
        o = (452 + r1.normal(0, 160), 905 + abs(r1.normal(0, 8)))
    SPARKS.append(dict(kind=kind, o=o, tb=r1.uniform(-0.8, 6.0), life=r1.uniform(0.7, 1.5),
                       k=r1.uniform(2.0, 3.6), wob=r1.normal(0, 0.35, 2),
                       b=r1.uniform(0.5, 1.0)))

S1KEYS = [(0.0, (450, 880, 1.45)), (2.0, (450, 872, 1.62), 'out'), (5.0, (452, 852, 2.05), 'io'),
          (6.0, (452, 838, 3.4), 'in')]
T_EVERY = text_layer('EVERY', 150)
T_JOURNEY = text_layer('JOURNEY', 210)
T_BEGINS = text_layer('BEGINS HERE.', 132, style='gold', tracking=0.04)


def scene1(t):
    cx, cy, s = kf(t, S1KEYS)
    cam = (cx, cy, s)
    # 2.5D parallax: runway foreground zooms faster than the sky/aircraft plane
    hy = H / 2 + (905 - cy) * s
    d = np.clip((YY[:, :1] - hy) / (H - hy + 1), 0, 1) ** 1.3
    par = 0.55 * (s / 1.45 - 1)
    seff = s * (1 + par * d)
    sx = cx + (XX - W / 2) / seff
    sy = cy + (YY - H / 2) / seff
    # heat haze around exhaust / landing gear
    m = (np.exp(-(((sx - 385) / 55) ** 2 + ((sy - 875) / 38) ** 2)) +
         np.exp(-(((sx - 520) / 55) ** 2 + ((sy - 875) / 38) ** 2)) +
         0.5 * np.exp(-((sy - 897) / 14) ** 2))
    sx = sx + 2.0 * m * np.sin(sy * 0.55 - t * 26)
    sy = sy + 1.0 * m * np.sin(sx * 0.45 + t * 19)
    img = cv2.remap(IMG1, sx, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    # engine / exhaust glow, flickering
    fl = 0.75 + 0.15 * math.sin(t * 31) + 0.1 * math.sin(t * 57 + 1)
    for p in ((385, 890), (520, 890)):
        x, y = to_out(p, cam)
        glow_dot(img, x, y, 34 * s, (1.0, 0.5, 0.15), 0.55 * fl)
        glow_dot(img, x, y, 12 * s, (1.0, 0.85, 0.6), 0.5 * fl)
    # landing lights + anamorphic flare
    lx, ly = to_out((452, 836), cam)
    pulse = 0.55 + 0.25 * ss(0, 5.8, t) + 0.1 * math.sin(t * 9)
    anamorphic(img, lx, ly, pulse * (1 + 2.5 * ss(5.5, 6.0, t)), length=500 + 400 * ss(4, 6, t))
    for p in ((390, 815), (515, 812)):
        x, y = to_out(p, cam)
        glow_dot(img, x, y, 9 * s, (1.0, 0.9, 0.75), 0.7)

    # sparks & dust flying toward camera
    vx, vy = to_out((452, 880), cam)
    lay = np.zeros_like(img)
    for sp in SPARKS:
        age = t - sp['tb']
        if not (0 <= age <= sp['life']):
            continue
        ox, oy = to_out(sp['o'], cam)
        def pos(a):
            e = math.exp(sp['k'] * a)
            return (vx + (ox - vx) * e + sp['wob'][0] * 220 * a * e,
                    vy + (oy - vy) * e + (sp['wob'][1] * 80 + 50) * a * e)
        x1, y1 = pos(age)
        x0, y0 = pos(max(0, age - 0.045))
        fade = min(1, age / 0.1) * (1 - age / sp['life']) ** 0.7
        e = math.exp(sp['k'] * age)
        if sp['kind'] == 'spark':
            th = min(4, max(1, int(0.6 + 0.7 * e)))
            col = np.float32([1.0, 0.42 + 0.25 * sp['b'], 0.12]) * fade * 1.1
            cv2.line(lay, (int(x0), int(y0)), (int(x1), int(y1)), col.tolist(), th, cv2.LINE_AA)
        else:
            r = max(2, int(2 + 3 * e))
            col = np.float32([0.9, 0.6, 0.4]) * fade * 0.25
            cv2.circle(lay, (int(x1), int(y1)), r, col.tolist(), -1, cv2.LINE_AA)
    img += blur(lay, 1.2) + blur(lay, 6) * 0.8
    return img, cam


def scene1_text(img, t):
    if 1.95 < t < 6.0:
        band(img, 150, 820, 0.38 * ss(1.95, 2.1, t) * (1 - ss(5.6, 5.95, t)))
    slam(img, t, 2.0, 5.65, T_EVERY, W / 2, 300, glow_amt=0.5)
    slam(img, t, 2.5, 5.65, T_JOURNEY, W / 2, 485, glow_amt=0.6)
    slam(img, t, 3.0, 5.65, T_BEGINS, W / 2, 665, glow=(1.0, 0.35, 0.3), glow_amt=0.6, shadow=0.8)
    return img


# ================================================================== SCENE 2
BP = load('2_blueprint')                       # 1019 x 670
OFF = 86
CH2, CW2 = BP.shape[0] + 2 * OFF, BP.shape[1]  # 1191 x 670
_bg = BP[8:40, 8:60].reshape(-1, 3).mean(0) * 0.9
CANVAS = np.ones((CH2, CW2, 3), np.float32) * _bg
gy, gx = np.mgrid[0:CH2, 0:CW2]
grid = ((gx % 20 == 0) | (gy % 20 == 0)).astype(np.float32) * 0.035 + \
       ((gx % 100 == 0) | (gy % 100 == 0)).astype(np.float32) * 0.05
CANVAS += grid[..., None] * np.float32([0.4, 0.7, 1.0])
CANVAS[OFF:OFF + BP.shape[0]] = BP
LUM2 = CANVAS @ LUMA
FAN = (343, 149 + OFF, 59)
PANELS = [  # x0, y0, x1, y1 (canvas coords), reveal start
    (0, 0, 670, 100 + OFF, 6.0), (0, 100 + OFF, 240, 280 + OFF, 6.0),
    (240, 90 + OFF, 420, 280 + OFF, 6.25), (420, 90 + OFF, 670, 280 + OFF, 6.25),
    (0, 280 + OFF, 670, 442 + OFF, 6.5), (0, 442 + OFF, 340, 596 + OFF, 6.75),
    (340, 442 + OFF, 670, 596 + OFF, 6.75), (0, 596 + OFF, 670, 736 + OFF, 7.0),
    (0, 736 + OFF, 670, CH2, 7.25),
]
S2KEYS = [(6.0, (335, 595, 1.62)), (7.4, (335, 575, 1.82), 'out'),
          (8.0, (FAN[0], FAN[1], 4.3), 'io5'), (9.0, (FAN[0] + 4, FAN[1] + 4, 4.7), 'lin'),
          (9.45, (575, 606, 4.0), 'io5'), (10.4, (568, 600, 4.4), 'lin'),
          (10.85, (545, 231, 3.6), 'io5'), (11.4, (532, 231, 3.9), 'lin'),
          (11.85, (402, 600, 3.3), 'io5'), (13.0, (398, 604, 4.3), 'in')]
WHIPS = [(7.4, 8.0), (9.0, 9.45), (10.4, 10.85), (11.4, 11.85)]
T_ENG = text_layer('ENGINEERED', 168)
T_TOFLY = text_layer('TO FLY.', 168, style='gold', tracking=0.04)
HUD = [  # t_in, t_out, label, value, x, y
    (8.45, 9.0, 'FAN DIAMETER', '68.3 IN', 250, 330), (8.6, 9.0, 'THRUST', '23,500 LBF', 830, 520),
    (9.5, 10.4, 'COCKPIT', 'FLY-BY-WIRE', 270, 330), (9.65, 10.4, 'CRUISE', 'MACH 0.78', 820, 520),
    (10.9, 11.4, 'BYPASS RATIO', '11 : 1', 260, 330), (11.0, 11.4, 'PRESSURE RATIO', '40 : 1', 800, 520),
    (11.9, 12.6, 'WINGSPAN', '35.80 M', 250, 330), (12.05, 12.6, 'RANGE', '6,300 KM', 820, 520),
]
r2 = np.random.default_rng(2)
FG_SPECKS = [(r2.uniform(0, CW2), r2.uniform(0, CH2), r2.uniform(1.3, 1.9)) for _ in range(70)]


def fan_spin_angle(t):
    # angular speed ramps from 2 to 30 rad/s as we zoom in on the fan
    a = 2 * (t - 6)
    a += 28 * max(0.0, t - 8.1) - 28 * 0.3 * (1 - math.exp(-max(0.0, t - 7.8) / 0.3))
    return a


def blueprint_canvas(t):
    can = CANVAS.copy()
    lum = LUM2.copy()
    fx, fy, fr = FAN
    pad = fr + 4
    patch = can[fy - pad:fy + pad, fx - pad:fx + pad].copy()
    M = cv2.getRotationMatrix2D((pad - 0.5, pad - 0.5), math.degrees(fan_spin_angle(t)), 1.0)
    rot = cv2.warpAffine(patch, M, (2 * pad, 2 * pad), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    yy, xx = np.mgrid[0:2 * pad, 0:2 * pad]
    cm = sstep(fr, fr - 3, np.hypot(xx - pad + 0.5, yy - pad + 0.5))[..., None]
    can[fy - pad:fy + pad, fx - pad:fx + pad] = rot * cm + patch * (1 - cm)
    lum[fy - pad:fy + pad, fx - pad:fx + pad] = can[fy - pad:fy + pad, fx - pad:fx + pad] @ LUMA

    lines = sstep(0.22, 0.55, lum)
    R = np.zeros((CH2, CW2), np.float32)
    E = np.zeros((CH2, CW2), np.float32)
    NE = np.zeros((CH2, CW2), np.float32)
    beat_pulse = math.exp(-((t - 6) % BEAT) / 0.12)
    for x0, y0, x1, y1, t0 in PANELS:
        u = (t - t0) / 0.38
        if u <= 0:
            continue
        w = x1 - x0
        front = x0 + u * (w + 60) - 30
        xs = np.arange(x0, x1, dtype=np.float32)
        rv = np.clip((front - xs) / 30, 0, 1)
        edge = np.exp(-((xs - front) / 9) ** 2) * (u < 1.1)
        R[y0:y1, x0:x1] = rv[None, :]
        E[y0:y1, x0:x1] = edge[None, :]
        neon = 0.45 + 0.55 * math.exp(-max(0.0, t - t0 - 0.38) / 0.5) + 0.25 * beat_pulse
        NE[y0:y1, x0:x1] = neon
    dim = 0.1 + 0.9 * R
    out = _bg + (can - _bg) * dim[..., None]
    ln = (lines * R)[..., None]
    cyan = np.float32([0.25, 0.8, 1.0])
    neon = ln * cyan * NE[..., None] * 0.9 + (lines * E)[..., None] * np.float32([1.0, 0.95, 0.85]) * 1.6
    out = out * (1 - 0.35 * ln * NE[..., None]) + neon
    out += (E * 0.12)[..., None] * cyan
    return out, neon


def scene2_cam(t):
    return kf(t, S2KEYS)


def scene2_frame(t):
    can, neon = blueprint_canvas(t)
    cam = scene2_cam(t)
    # temporal supersampling during whip pans -> real motion blur
    sub = 1
    for a, b in WHIPS:
        if a < t < b:
            sub = 7
    if sub == 1:
        img = warp(can, cam)
        gl = warp(neon, cam, k=0.25, interp=cv2.INTER_LINEAR)
    else:
        img = np.zeros((H, W, 3), np.float32)
        gl = np.zeros((H // 4, W // 4, 3), np.float32)
        for i in range(sub):
            c = scene2_cam(t - (i / (sub - 1) - 0.5) / FPS * 1.2)
            img += warp(can, c, interp=cv2.INTER_LINEAR)
            gl += warp(neon, c, k=0.25, interp=cv2.INTER_LINEAR)
        img /= sub
        gl /= sub
    gl = cv2.GaussianBlur(gl, (0, 0), 2.5) * 1.2 + cv2.GaussianBlur(gl, (0, 0), 9) * 1.4
    img += cv2.resize(gl, (W, H), interpolation=cv2.INTER_LINEAR)
    # parallax foreground specks (closer layer moves faster)
    cx, cy, s = cam
    for px, py, f in FG_SPECKS:
        x = W / 2 + (px - cx) * s * f
        y = H / 2 + (py - cy) * s * f
        if -20 < x < W + 20 and -20 < y < H + 20:
            glow_dot(img, x, y, 2.5 * f, (0.5, 0.85, 1.0), 0.35)
    # scan line sweep
    sy = int(((t - 6) * 900) % (H + 400)) - 200
    if 0 <= sy < H:
        y0, y1 = max(0, sy - 30), min(H, sy + 30)
        img[y0:y1] += (np.exp(-((np.arange(y0, y1) - sy) / 10.0) ** 2) * 0.08)[:, None, None] * \
            np.float32([0.4, 0.8, 1.0])
    return img, cam


def hud_box(img, t, t_in, t_out, label, value, x, y):
    u = t - t_in
    if u < 0 or t > t_out + 0.15:
        return
    op = min(1, u / 0.06) * (1 - ss(t_out, t_out + 0.15, t))
    if u < 0.2 and int(u * 60) % 3 == 1:
        op *= 0.3  # flicker-on
    vy = min(1, u / 0.1)
    n_chars = int(len(value) * min(1, u / 0.25)) or 1
    lab = text_layer(label, 34, INTER_SB, 'cyan', tracking=0.18)
    val = text_layer(value[:n_chars], 92, ANTON, 'white', tracking=0.03)
    bw = max(lab[1].shape[1], text_layer(value, 92, ANTON, 'white', 0.03)[1].shape[1]) + 50
    bh = int(210 * vy)
    x = min(max(x, bw / 2 + 50), W - bw / 2 - 50)
    x0, y0 = int(x - bw / 2), int(y - bh / 2)
    x1, y1 = x0 + bw, y0 + bh
    xa, xb, ya, yb = max(x0, 0), min(x1, W), max(y0, 0), min(y1, H)
    if xb > xa and yb > ya:
        img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - 0.55 * op) + np.float32([0.0, 0.05, 0.1]) * 0.55 * op
    c = (np.float32([0.3, 0.85, 1.0]) * 1.4 * op).tolist()
    L = 26
    for (px, py, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(img, (px, py), (px + dx * L, py), c, 3, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * L), c, 3, cv2.LINE_AA)
    if vy >= 1:
        blit_text(img, lab, x, y - 62, 1.0, op, (0.2, 0.7, 1.0), 0.3, 0)
        vw = val[1].shape[1]
        full_w = text_layer(value, 92, ANTON, 'white', 0.03)[1].shape[1]
        blit_text(img, val, x - (full_w - vw) / 2, y + 30, 1.0, op, (0.2, 0.7, 1.0), 0.35, 0)


def scene2_text(img, t):
    for h in HUD:
        hud_box(img, t, *h)
    if 7.9 < t < 12.95:
        band(img, 1330, 1800, 0.6 * ss(7.9, 8.1, t) * (1 - ss(12.6, 12.95, t)))
    slam(img, t, 8.0, 12.55, T_ENG, W / 2, 1480, glow=(0.2, 0.7, 1.0), glow_amt=0.55, exit='glitch')
    slam(img, t, 8.5, 12.55, T_TOFLY, W / 2, 1660, glow=(1.0, 0.4, 0.2), glow_amt=0.7, exit='glitch')
    return img


# ================================================================== SCENE 3
IMG3 = load('3_gate')
_g3 = cv2.cvtColor((IMG3 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
EDGES3 = cv2.Canny(cv2.GaussianBlur(_g3, (0, 0), 1.6), 40, 110).astype(np.float32) / 255
EDGES3 = np.maximum(EDGES3, blur(EDGES3, 1.0) * 2)
SKY3 = sstep(690, 600, np.arange(IMG3.shape[0], dtype=np.float32))[:, None, None]
SKY_GRAD = np.linspace(0, 1, IMG3.shape[0], dtype=np.float32)[:, None, None]
S3KEYS = [(13.0, (330, 800, 2.5)), (14.1, (430, 880, 2.05), 'outx'), (14.7, (480, 810, 1.5), 'io'),
          (16.8, (520, 815, 1.5), 'lin'), (17.5, (560, 860, 1.6), 'io'),
          (18.3, (737, 1085, 2.7), 'io5'), (19.0, (752, 1098, 3.05), 'out'),
          (20.0, (758, 1102, 30.0), 'inx')]
r3 = np.random.default_rng(3)
APT_LIGHTS = [((r3.uniform(10, 820), r3.uniform(668, 700)), r3.uniform(15.0, 17.2),
               r3.choice([0, 1, 2])) for _ in range(46)]
APT_LIGHTS += [((120, 641), 15.3, 0), ((156, 659), 15.5, 0), ((512, 656), 15.7, 0), ((272, 667), 15.9, 0),
               ((35, 663), 16.1, 0), ((230, 672), 16.2, 0)]
BEACONS = [(185, 643, 0.0), (657, 643, 0.4), (250, 704, 0.2), (662, 712, 0.7), (777, 572, 0.55)]
T_READY = text_layer('READY FOR', 150)
T_TAKEOFF = text_layer('TAKEOFF.', 228, style='gold', tracking=0.04)


def scene3_source(t):
    u = ss(13, 19, t)
    tint = np.float32([1.0 + 0.12 * u, 1.0 - 0.08 * u, 1.0 + 0.05 * u])
    top = np.float32([0.75 - 0.25 * u, 0.8 - 0.25 * u, 1.05])
    src = IMG3 * (1 - SKY3) + SKY3 * (IMG3 * tint * (1 - 0.35 * (1 - SKY_GRAD) * u) +
                                      (1 - SKY_GRAD) ** 2 * (top - 0.5) * 0.25 * u)
    return src


def scene3_frame(t):
    cam = kf(t, S3KEYS)
    src = scene3_source(t)
    if t >= 19.0:
        # rapid zoom through the windshield: radial zoom blur
        n = 6
        img = np.zeros((H, W, 3), np.float32)
        spread = 0.08 * ss(19.0, 19.6, t)
        for i in range(n):
            c = (cam[0], cam[1], cam[2] * (1 - spread * i / (n - 1)))
            img += warp(src, c, interp=cv2.INTER_LINEAR)
        img /= n
    elif 17.5 < t < 18.3:
        img = np.zeros((H, W, 3), np.float32)
        for i in range(5):
            img += warp(src, kf(t - (i / 4 - 0.5) / FPS * 1.3, S3KEYS), interp=cv2.INTER_LINEAR)
        img /= 5
    else:
        img = warp(src, cam)
    # neon wireframe morph (blueprint -> real aircraft)
    if t < 13.5:
        m = ss(13.05, 13.45, t)
        e = warp(EDGES3, cam, interp=cv2.INTER_LINEAR)
        e = e[..., None] * np.float32([0.3, 0.85, 1.0])
        img = img * m + (e * 2.2 + blur(e, 6) * 2.5) * (1 - m) * (1 - 0.5 * m) + \
            img * 0.08 * (1 - m)
    # airport lights flicker on + aircraft beacons
    s = cam[2]
    if t < 19.4:
        for (p, ton, kind) in APT_LIGHTS:
            if t < ton:
                continue
            a = t - ton
            on = 1.0 if a > 0.25 else (1.0 if int(a * 40 + p[0]) % 3 else 0.15)
            x, y = to_out(p, cam)
            col = [(1.0, 0.75, 0.45), (1.0, 0.9, 0.8), (0.6, 0.8, 1.0)][kind]
            glow_dot(img, x, y, 2.6 * s, col, 0.9 * on)
            glow_dot(img, x, y, 9 * s, col, 0.12 * on)
        for bx, by, ph in BEACONS:
            if ((t + ph) % 1.0) < 0.12:
                x, y = to_out((bx, by), cam)
                glow_dot(img, x, y, 3 * s, (1.0, 0.15, 0.1), 1.5)
                glow_dot(img, x, y, 14 * s, (1.0, 0.1, 0.05), 0.3)
        # taxiing traffic: moving light pairs along the far apron
        for k, (y0, sp, ph) in enumerate(((708, 22, 0), (698, -15, 400), (716, 30, 650))):
            px = (ph + sp * (t - 13)) % 830
            x, y = to_out((px, y0), cam)
            glow_dot(img, x, y, 2.5 * s, (1.0, 0.95, 0.85), 1.0)
            glow_dot(img, x + 7 * s, y, 2.5 * s, (1.0, 0.95, 0.85), 1.0)
            glow_dot(img, x + 3 * s, y - 3 * s, 2 * s, (1.0, 0.2, 0.1), 1.2 if (t * 1.3 + k) % 1 < 0.15 else 0)
    # low sun flare skimming the horizon
    if t < 19.5:
        x, y = to_out((-40, 660), cam)
        anamorphic(img, x, y, 0.45, length=700, thick=4, color=(1.0, 0.55, 0.3), core_r=90, ghosts=True)
    # darken into the windshield
    if t > 19.3:
        img *= 1 - 0.5 * ss(19.3, 19.85, t)
    return img, cam


def scene3_text(img, t):
    if 14.95 < t < 17.7:
        band(img, 150, 720, 0.4 * ss(14.95, 15.1, t) * (1 - ss(17.35, 17.7, t)))
    slam(img, t, 15.0, 17.35, T_READY, W / 2, 330, glow_amt=0.5)
    slam(img, t, 15.5, 17.35, T_TAKEOFF, W / 2, 545, glow=(1.0, 0.35, 0.3), glow_amt=0.6, shadow=0.8)
    return img


# ================================================================== SCENE 4
IMG4 = load('4_cockpit')
H4, W4 = IMG4.shape[:2]
_L4 = IMG4 @ LUMA
_win = (sstep(0.26, 0.36, _L4)).astype(np.float32)
_win[:205] = 0
_win[800:] = 0
_win[:, :38] = 0
_win[:225, 800:] = 0
_win = cv2.morphologyEx(_win, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
WIN4 = blur(_win, 2.0)
CLOUD4 = (WIN4 * sstep(452, 500, np.arange(H4, dtype=np.float32))[:, None])[..., None]
VP4 = (440.0, 428.0)
SUN4 = (272.0, 412.0)
_yy4, _xx4 = np.mgrid[0:H4, 0:W4].astype(np.float32)
S4KEYS = [(20.0, (420, 470, 2.7)), (20.9, (440, 565, 1.5), 'outx'), (27.0, (440, 610, 1.78), 'io')]
INSTR = [((412, 883), 46, (1.0, 0.6, 0.25)), ((535, 900), 50, (0.3, 0.7, 1.0)),
         ((655, 910), 40, (1.0, 0.55, 0.2)), ((773, 930), 38, (1.0, 0.6, 0.25)),
         ((650, 80), 60, (1.0, 0.45, 0.15)), ((720, 745), 50, (1.0, 0.5, 0.15)),
         ((760, 1220), 40, (1.0, 0.45, 0.2))]
_rays_noise = np.random.default_rng(4).random(720).astype(np.float32)
_rays_noise = np.convolve(np.tile(_rays_noise, 3), np.ones(5) / 5, 'same')[720:1440] ** 3
T_ABOVE = text_layer('ABOVE', 220)
T_ITALL = text_layer('IT ALL.', 220, style='gold', tracking=0.04)


def cloud_phase(t):
    u = max(0.0, t - 20)
    return u / 1.5 + 1.1 * 0.7 * (1 - math.exp(-u / 0.7))


def scene4_source(t):
    ph = cloud_phase(t)
    acc = np.zeros_like(IMG4)
    for k in (0.0, 0.5):
        f = (ph + k) % 1.0
        z = 1 + 0.7 * f
        w = 1 - abs(2 * f - 1)
        mx = VP4[0] + (_xx4 - VP4[0]) / z
        my = VP4[1] + (_yy4 - VP4[1]) / z
        acc += cv2.remap(IMG4, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * w
    return IMG4 * (1 - CLOUD4) + acc * CLOUD4


def scene4_frame(t):
    cam = kf(t, S4KEYS)
    src = scene4_source(t)
    if t < 20.5:  # burst out of the zoom: radial blur decaying
        img = np.zeros((H, W, 3), np.float32)
        spread = 0.12 * (1 - ss(20.0, 20.5, t))
        for i in range(5):
            img += warp(src, (cam[0], cam[1], cam[2] * (1 + spread * i / 4)), interp=cv2.INTER_LINEAR)
        img /= 5
    else:
        img = warp(src, cam)
    win = warp(WIN4, cam, interp=cv2.INTER_LINEAR)
    s = cam[2]
    sx, sy = to_out(SUN4, cam)
    burst = 0.45 + 1.3 * math.exp(-max(0.0, t - 20) / 0.6)
    pump = sum(math.exp(-(t - k) / 0.12) for k in DROP_KICKS if 0 <= t - k < 0.6)
    # god rays (quarter-res)
    q = 4
    yq, xq = YY[::q, ::q], XX[::q, ::q]
    ang = (np.arctan2(yq - sy, xq - sx) + math.pi) / (2 * math.pi) * 720
    rot = (t - 20) * 18
    idx = ((ang + rot) % 720).astype(np.int32)
    r = np.hypot(xq - sx, yq - sy)
    rays = _rays_noise[idx] * np.exp(-r / (700 * (0.6 + 0.4 * burst))) * (1 - np.exp(-r / 40))
    rays = cv2.resize(cv2.GaussianBlur(rays, (0, 0), 1.2), (W, H), interpolation=cv2.INTER_LINEAR)
    img += (rays * (0.25 + 0.75 * win) * (burst + 0.25 * pump) * 0.45)[..., None] * np.float32([1.0, 0.62, 0.32])
    anamorphic(img, sx, sy, 0.3 * burst + 0.12 * pump, length=850, thick=6, color=(1.0, 0.55, 0.35),
               core=(1.0, 0.85, 0.6), core_r=50 * s / 1.5)
    # instruments glow & pulse on the beat
    for p, rr, col in INSTR:
        x, y = to_out(p, cam)
        glow_dot(img, x, y, rr * s, col, 0.08 + 0.18 * pump + 0.05 * math.sin(t * 7 + p[0]))
    # PFD attitude display 'alive': flickering blue
    x, y = to_out((535, 905), cam)
    glow_dot(img, x, y, 22 * s, (0.3, 0.7, 1.0), 0.25 + 0.1 * math.sin(t * 23))
    return img, cam


def scene4_text(img, t):
    if t > 20.9:
        band(img, 1250, 1850, 0.55 * ss(20.9, 21.1, t) * (1 - ss(26.7, 27.0, t)))
    slam(img, t, 21.0, 26.65, T_ABOVE, W / 2, 1450, glow_amt=0.55)
    slam(img, t, 21.5, 26.65, T_ITALL, W / 2, 1680, glow=(1.0, 0.35, 0.3), glow_amt=0.8)
    return img


# ================================================================== SCENE 5
def make_emblem(size=760):
    S = 4
    n = size * S
    im = Image.new('L', (n, n), 0)
    d = ImageDraw.Draw(im)
    c = n / 2
    R = n * 0.46
    d.ellipse([c - R, c - R, c + R, c + R], outline=255, width=int(n * 0.022))

    def blade(p0, p1, p2, w0, w1, steps=80):
        pts_l, pts_r = [], []
        for i in range(steps + 1):
            u = i / steps
            x = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u * u * p2[0]
            y = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u * u * p2[1]
            dx = 2 * (1 - u) * (p1[0] - p0[0]) + 2 * u * (p2[0] - p1[0])
            dy = 2 * (1 - u) * (p1[1] - p0[1]) + 2 * u * (p2[1] - p1[1])
            ln = math.hypot(dx, dy) + 1e-9
            nx, ny = -dy / ln, dx / ln
            w = (w0 + (w1 - w0) * u) * math.sin(math.pi * min(1, u * 1.15)) ** 0.6
            pts_l.append((x + nx * w, y + ny * w))
            pts_r.append((x - nx * w, y - ny * w))
        d.polygon(pts_l + pts_r[::-1], fill=255)

    # two swept wing blades rising to the upper right + contrail
    blade((c - R * 0.95, c + R * 0.45), (c - R * 0.1, c + R * 0.35), (c + R * 0.95, c - R * 0.55), n * 0.07, n * 0.02)
    blade((c - R * 0.7, c + R * 0.78), (c + R * 0.05, c + R * 0.62), (c + R * 0.85, c - R * 0.05), n * 0.04, n * 0.012)
    # four-point star (sun)
    sx, sy, sr = c + R * 0.38, c - R * 0.42, n * 0.07
    d.polygon([(sx, sy - sr), (sx + sr * 0.22, sy - sr * 0.22), (sx + sr, sy), (sx + sr * 0.22, sy + sr * 0.22),
               (sx, sy + sr), (sx - sr * 0.22, sy + sr * 0.22), (sx - sr, sy), (sx - sr * 0.22, sy - sr * 0.22)],
              fill=255)
    im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255


EMB = make_emblem(640)
_eh = EMB.shape[0]
_u = np.linspace(0, 1, _eh, dtype=np.float32)[:, None]
GOLD = np.where(_u < 0.5, np.float32([1.0, 0.9, 0.6]) * (1 - _u * 2) + np.float32([0.95, 0.68, 0.25]) * _u * 2,
                np.float32([0.95, 0.68, 0.25]) * (2 - _u * 2) + np.float32([0.6, 0.36, 0.1]) * (_u * 2 - 1))
GOLD = np.repeat(GOLD[:, None, :], _eh, 1).astype(np.float32)
_ey, _ex = np.mgrid[0:_eh, 0:_eh].astype(np.float32)
EMB_ANG = (np.arctan2(_ex - _eh / 2, -(_ey - _eh / 2)) + math.pi) / (2 * math.pi)  # 0..1 from bottom
T_SLOGAN = text_layer('FLY BEYOND.', 120, CINZEL, 'gold', tracking=0.16, variation=b'Bold')
r5 = np.random.default_rng(5)
DUST = [(r5.uniform(0, W), r5.uniform(0, H), r5.uniform(-12, 12), r5.uniform(-40, -10), r5.uniform(1, 3.5),
         r5.uniform(0, 6)) for _ in range(90)]


def scene5_frame(t):
    img = np.zeros((H, W, 3), np.float32)
    u = t - 27.0
    # warm backglow
    glow_dot(img, W / 2, 820, 380, (0.55, 0.25, 0.08), 0.35 * ss(0.0, 0.8, u))
    # emblem: ring draws on, blades fade/scale in
    draw = ss(0.02, 0.6, u)
    reveal = sstep(draw + 0.02, draw - 0.02, EMB_ANG)
    op = ss(0.0, 0.25, u)
    sc = 1.12 - 0.12 * EASE['outx'](min(1, u / 1.2))
    a = EMB * np.maximum(reveal, ss(0.25, 0.65, u)) * op
    col = GOLD * a[..., None]
    # light sweep across the emblem
    for t0, dur, amp in ((0.45, 0.8, 1.4), (1.6, 0.8, 0.9)):
        v = (u - t0) / dur
        if 0 <= v <= 1:
            pos = -0.4 + 1.8 * v
            dist = (_ex + _ey * 0.45) / (_eh * 1.45) - pos
            col += (np.exp(-(dist / 0.05) ** 2) * a * amp)[..., None] * np.float32([1.0, 0.95, 0.8])
    M = np.float32([[sc, 0, W / 2 - sc * _eh / 2], [0, sc, 800 - sc * _eh / 2]])
    aa = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)
    cc = cv2.warpAffine(col, M, (W, H), flags=cv2.INTER_LINEAR)
    img += qblur(cc, 30) * 0.9
    img = img * (1 - aa[..., None]) + cc
    # slogan with tracking expansion
    if u >= 1.0:
        v = u - 1.0
        sc2 = 1.0 + 0.25 * math.exp(-v / 0.12)
        op2 = min(1, v / 0.15) * (1 - ss(2.75, 3.0, u))
        blit_text(img, T_SLOGAN, W / 2, 1340, sc2 * (1 + 0.02 * v), op2, (1.0, 0.6, 0.2), 0.5, 0)
        if v < 1.0:  # sweep across slogan
            p = -200 + v * 1500
            x0, x1 = int(max(0, p - 80)), int(min(W, p + 80))
            if x1 > x0:
                img[1270:1410, x0:x1] *= 1 + 0.8 * np.exp(-((np.arange(x0, x1) - p) / 30) ** 2)[None, :, None]
    # thin gold rules
    if u > 1.2:
        k = ss(1.2, 1.7, u) * (1 - ss(2.75, 3.0, u))
        hw = int(170 * k)
        cv2.line(img, (W // 2 - hw, 1450), (W // 2 + hw, 1450), (0.85 * k, 0.6 * k, 0.25 * k), 2, cv2.LINE_AA)
    # gold dust
    for x, y, vx, vy, r, ph in DUST:
        px, py = x + vx * u, (y + vy * u * 3) % H
        tw = 0.5 + 0.5 * math.sin(u * 4 + ph)
        glow_dot(img, px, py, r, (1.0, 0.75, 0.35), 0.35 * tw * ss(0.2, 1.0, u))
    img *= 1 - ss(2.75, 3.0, u)
    return img, (W / 2, H / 2, 1.0)


# ================================================================== compose
def render_frame(t):
    if t < 6.0:
        img, cam = scene1(t)
        sc = 1
    elif t < 13.0:
        img, cam = scene2_frame(t)
        sc = 2
    elif t < 20.0:
        img, cam = scene3_frame(t)
        sc = 3
    elif t < 27.0:
        img, cam = scene4_frame(t)
        sc = 4
    else:
        img, cam = scene5_frame(t)
        sc = 5

    if sc != 5:
        img = bloom(img, 0.82 if sc == 4 else 0.7, 0.55 if sc != 2 else 0.4)
        img = grade(img, sat={1: 1.28, 2: 1.1, 3: 1.25, 4: 1.12}[sc], curve=0.35)
        if sc == 4:  # beat exposure pump
            pump = sum(math.exp(-(t - k) / 0.1) for k in DROP_KICKS if 0 <= t - k < 0.5)
            img *= 1 + 0.06 * pump
        lk = light_leaks(t, leak_amt(t))
        if lk is not None:
            img = screen(img, lk)
    # typography
    if sc == 1:
        img = scene1_text(img, t)
    elif sc == 2:
        img = scene2_text(img, t)
    elif sc == 3:
        img = scene3_text(img, t)
    elif sc == 4:
        img = scene4_text(img, t)
    # flash / glitch / shake
    f = flash_amt(t)
    if f > 0.002:
        tint = np.float32([1.0, 0.92, 0.85]) if t < 13.5 and t > 12 else np.float32([1.0, 0.95, 0.9])
        if 12 < t < 13.5:
            tint = np.float32([0.75, 0.95, 1.0])
        img = img * (1 - min(f, 1) * 0.85) + tint * min(f, 1.0) * 1.05
    g = glitch_amt(t)
    if g > 0:
        img = glitch(img, g, int(t * FPS))
    e = impact_env(t)
    if e > 0.01 and sc != 5:
        r = np.random.default_rng(int(t * FPS) + 99)
        ox, oy = r.normal(0, 14 * e), r.normal(0, 18 * e)
        zoom = 1.0 + 0.02 * min(e, 2)
        M = np.float32([[zoom, 0, W / 2 * (1 - zoom) + ox], [0, zoom, H / 2 * (1 - zoom) + oy]])
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if e > 0.5:
            img = chroma_shift(img, 3 * e)
    if sc != 5:
        img *= VIGNETTE
    # film grain (stronger in mid-tones)
    L = np.clip(img @ LUMA, 0, 1)
    gr = GRAIN[int(t * FPS) % len(GRAIN)]
    img += (gr * (0.018 + 0.022 * (1 - np.abs(2 * L - 1))))[..., None]
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def _frame(i):
    return render_frame(i / FPS).tobytes()


def main():
    os.makedirs(BUILD, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else 'video'
    if mode == 'stills':
        times = [float(x) for x in sys.argv[2:]]
        with Pool(4) as p:
            frames = p.map(render_frame, times)
        for t, fr in zip(times, frames):
            out = os.path.join(BUILD, f'still_{t:05.2f}.jpg')
            cv2.imwrite(out, fr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(out)
        return
    wav = os.path.join(BUILD, 'soundtrack.wav')
    if not os.path.exists(wav):
        subprocess.check_call([sys.executable, os.path.join(HERE, 'audio.py'), wav])
    out = os.path.join(BUILD, 'airline_commercial_30s.mp4')
    n = int(DUR * FPS)
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-i', wav,
           '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p',
           '-profile:v', 'high', '-tune', 'grain',
           '-af', 'loudnorm=I=-14:TP=-1.0:LRA=11', '-ar', '48000', '-c:a', 'aac', '-b:a', '256k',
           '-movflags', '+faststart', '-shortest', out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(4) as p:
        for i, buf in enumerate(p.imap(_frame, range(n), chunksize=2)):
            ff.stdin.write(buf)
            if i % 60 == 0:
                print(f'frame {i}/{n}', flush=True)
    ff.stdin.close()
    ff.wait()
    print('wrote', out)


if __name__ == '__main__':
    main()
