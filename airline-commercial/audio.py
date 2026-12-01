"""Synthesized soundtrack for the 30s airline spot.

Hybrid trailer cue (strings + synth bass + heavy drums) at 120 BPM in D minor.
Every scene cut sits on a beat: 6s, 13s, 20s (bass drop), 27s (final hit).
Writes a 48 kHz stereo WAV.
"""
import sys
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
DUR = 30.0
N = int(SR * DUR)
BPM = 120
BEAT = 60 / BPM
rng = np.random.default_rng(7)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(dur):
    return np.arange(int(dur * SR)) / SR


class Bus:
    def __init__(self):
        self.L = np.zeros(N)
        self.R = np.zeros(N)

    def add(self, sig, start, gain=1.0, pan=0.0):
        """pan -1..1, or a per-sample array."""
        i0 = int(start * SR)
        if i0 >= N:
            return
        if i0 < 0:
            sig = sig[-i0:]
            if np.ndim(pan):
                pan = pan[-i0:]
            i0 = 0
        n = min(len(sig), N - i0)
        s = sig[:n] * gain
        p = pan[:n] if np.ndim(pan) else pan
        gl = np.cos((p + 1) * np.pi / 4)
        gr = np.sin((p + 1) * np.pi / 4)
        self.L[i0:i0 + n] += s * gl * np.sqrt(2)
        self.R[i0:i0 + n] += s * gr * np.sqrt(2)

    def stereo(self):
        return np.stack([self.L, self.R], 1)


def lp(x, fc, order=2):
    sos = signal.butter(order, min(fc, SR * 0.45), 'low', fs=SR, output='sos')
    return signal.sosfilt(sos, x)


def hp(x, fc, order=2):
    sos = signal.butter(order, fc, 'high', fs=SR, output='sos')
    return signal.sosfilt(sos, x)


def bp(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, min(hi, SR * 0.45)], 'band', fs=SR, output='sos')
    return signal.sosfilt(sos, x)


def sweep_filter(x, fc_curve, kind='low', q_bw=0.5, block=256):
    """Time-varying filter: per-block coefficient update with carried state."""
    out = np.zeros_like(x)
    zi = np.zeros((1, 2))
    for i in range(0, len(x), block):
        fc = float(np.clip(fc_curve[min(i, len(fc_curve) - 1)], 30, SR * 0.45))
        if kind == 'band':
            lo, hi = fc * (1 - q_bw), fc * (1 + q_bw)
            sos = signal.butter(1, [max(lo, 20), min(hi, SR * 0.45)], 'band', fs=SR, output='sos')
        else:
            sos = signal.butter(2, fc, kind, fs=SR, output='sos')
        out[i:i + block], zi = signal.sosfilt(sos, x[i:i + block], zi=zi)
    return out


def saw(freq, dur, phase=None):
    t = tt(dur)
    ph = (freq * t + (rng.random() if phase is None else phase)) % 1.0
    return 2 * ph - 1


def supersaw(freq, dur, voices=7, cents=18):
    out = np.zeros(int(dur * SR))
    for v in range(voices):
        d = (v - (voices - 1) / 2) / ((voices - 1) / 2) * cents
        out += saw(freq * 2 ** (d / 1200), dur)
    return out / voices


def env(n, a=0.005, r=0.1, hold=None):
    """Attack / hold / release envelope over n samples."""
    e = np.ones(n)
    na = max(1, int(a * SR))
    nr = max(1, int(r * SR))
    e[:na] = np.linspace(0, 1, na)
    if nr < n:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def expdec(n, tau):
    return np.exp(-np.arange(n) / (tau * SR))


def noise(dur):
    return rng.standard_normal(int(dur * SR))


# ---------------------------------------------------------------- instruments
def kick(big=False):
    d = 0.9 if big else 0.5
    t = tt(d)
    f = 42 + 130 * np.exp(-t / 0.035)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) * expdec(len(t), 0.32 if big else 0.18)
    click = hp(noise(d), 2000) * expdec(len(t), 0.004) * 0.4
    s = s + click
    return np.tanh(s * (2.6 if big else 1.8)) * 0.9


def snare(big=False):
    d = 0.6
    t = tt(d)
    body = np.sin(2 * np.pi * 185 * t) * expdec(len(t), 0.06)
    nz = bp(noise(d), 900, 9000) * expdec(len(t), 0.16 if big else 0.1)
    return np.tanh((body * 0.7 + nz * 0.9) * 1.6) * 0.8


def tom(f0=95):
    d = 0.8
    t = tt(d)
    f = f0 * (0.65 + 0.6 * np.exp(-t / 0.05))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * expdec(len(t), 0.25)
    s += lp(noise(d), 600) * expdec(len(t), 0.05) * 0.5
    return np.tanh(s * 1.5)


def hat(open_=False):
    d = 0.3 if open_ else 0.06
    return hp(noise(d), 7000, 4) * expdec(int(d * SR), 0.08 if open_ else 0.015) * 0.5


def boom(d=3.0, f_hi=110, f_lo=28):
    """Cinematic sub impact."""
    t = tt(d)
    f = f_lo + (f_hi - f_lo) * np.exp(-t / 0.18)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * expdec(len(t), 0.9)
    s += lp(noise(d), 180, 4) * expdec(len(t), 0.35) * 1.2
    s += bp(noise(d), 200, 3000) * expdec(len(t), 0.05) * 0.6
    return np.tanh(s * 2.0) * 0.9


def whoosh(d=0.8, up=True, peak=0.6):
    n = int(d * SR)
    x = np.linspace(0, 1, n)
    fc = (400 + 6000 * x ** 2) if up else (6000 - 5500 * x ** 0.6)
    s = sweep_filter(noise(d), fc, 'band', 0.45)
    a = np.where(x < peak, (x / peak) ** 2.2, ((1 - x) / (1 - peak)) ** 1.4)
    return s * a / (np.abs(s).max() + 1e-9)


def riser(d, f0=300, f1=9000):
    n = int(d * SR)
    x = np.linspace(0, 1, n)
    fc = f0 * (f1 / f0) ** (x ** 1.5)
    s = sweep_filter(noise(d), fc, 'band', 0.35)
    s /= np.abs(s).max() + 1e-9
    tone_f = 180 * (8 ** (x ** 1.8))
    tone = np.sin(2 * np.pi * np.cumsum(tone_f) / SR) * 0.35
    tone += np.sin(2 * np.pi * np.cumsum(tone_f * 1.505) / SR) * 0.2
    return (s * 0.8 + tone) * x ** 2.2


def reverse_cymbal(d=1.5):
    n = int(d * SR)
    x = np.linspace(0, 1, n)
    return hp(noise(d), 4000, 3) * (x ** 4) * 0.6


def strings_note(midi, dur, bright=2500, vib=True):
    f = mtof(midi)
    t = tt(dur)
    if vib:
        f = f * (1 + 0.004 * np.sin(2 * np.pi * 5.2 * t) * np.clip(t / 0.4, 0, 1))
        ph = np.cumsum(f) / SR
        out = np.zeros(len(t))
        for d in (-9, -3, 3, 9):
            p = (ph * 2 ** (d / 1200) + rng.random()) % 1
            out += 2 * p - 1
        out /= 4
    else:
        out = supersaw(f, dur, 5, 12)
    return lp(out, bright, 2)


def pluck(midi, d=0.35):
    f = mtof(midi)
    t = tt(d)
    sq = np.sign(np.sin(2 * np.pi * f * t)) * 0.5 + saw(f, d) * 0.5
    return lp(sq, 3500) * expdec(len(t), 0.09)


def braam(midis, d=1.9):
    n = int(d * SR)
    out = np.zeros(n)
    for m in midis:
        out += supersaw(mtof(m), d, 5, 25)
    x = np.linspace(0, 1, n)
    fc = 250 + 2200 * np.exp(-x * 4) * np.clip(x * 30, 0, 1)
    out = sweep_filter(out, fc, 'low')
    out = np.tanh(out * 2.5) * env(n, 0.02, 0.4)
    return out


def reese(midi, d):
    n = int(d * SR)
    f = mtof(midi)
    s = saw(f * 2 ** (8 / 1200), d) + saw(f * 2 ** (-8 / 1200), d)
    s = lp(np.tanh(s * 1.8), 520, 2)
    sub = np.sin(2 * np.pi * f / 2 * tt(d))
    return (s * 0.6 + sub * 0.8) * env(n, 0.005, 0.05)


def beep(f=1400, d=0.09):
    t = tt(d)
    return np.sin(2 * np.pi * f * t) * env(len(t), 0.003, 0.03) * 0.5


def shimmer(d=2.5):
    t = tt(d)
    out = np.zeros(len(t))
    for i, m in enumerate([86, 90, 93, 98, 102]):
        out += np.sin(2 * np.pi * mtof(m) * t + i) * (0.5 + 0.5 * np.sin(2 * np.pi * (6 + i) * t))
    return out / 5 * env(len(t), 0.3, 1.2)


def make_ir(d=2.8, decay=0.9, seed=3):
    r = np.random.default_rng(seed)
    n = int(d * SR)
    e = np.exp(-np.arange(n) / (decay * SR / 6.9))
    ir = np.stack([r.standard_normal(n) * e, r.standard_normal(n) * e], 1)
    ir[:, 0] = lp(ir[:, 0], 7000)
    ir[:, 1] = lp(ir[:, 1], 7000)
    ir /= np.sqrt((ir ** 2).sum(0, keepdims=True))
    return ir


def reverb(st, ir, wet=0.35):
    out = np.zeros_like(st)
    mono = st.mean(1)
    for c in range(2):
        out[:, c] = signal.fftconvolve(mono, ir[:, c])[:len(mono)]
    return st * (1 - wet) + out * wet * 1.6


def duck_curve(kick_times, depth=0.6, rel=0.22):
    g = np.ones(N)
    for kt in kick_times:
        i = int(kt * SR)
        n = int(rel * SR)
        seg = 1 - depth * np.exp(-np.arange(n) / (rel * SR / 4))
        j = min(N, i + n)
        g[i:j] = np.minimum(g[i:j], seg[:j - i])
    return g


# ------------------------------------------------------------------- score
# chord roots/voicings (MIDI) per 2s bar
CH = {
    'Dm': [50, 53, 57], 'Bb': [46, 50, 53], 'F': [53, 57, 60], 'C': [48, 52, 55],
    'Gm': [55, 58, 62], 'A': [45, 49, 52],
}
BARS = ['Dm', 'Dm', 'Dm',            # 0-6 tense pulse
        'Dm', 'Bb', 'F', 'C',        # 6-14
        'Dm', 'Bb', 'A',             # 14-20 build -> dominant
        'Dm', 'Bb', 'F', 'A']        # 20-28 drop (A on 26-27 -> D at 27)


def chord_at(t):
    return BARS[min(int(t // 2), len(BARS) - 1)]


def build():
    music = Bus()     # dry
    verb = Bus()      # reverb send
    drums = Bus()
    sfx = Bus()

    # ---- pad / strings bed, crescendo
    for b, name in enumerate(BARS):
        t0 = b * 2.0
        if t0 >= 27:
            break
        d = min(2.0, 27 - t0) + 0.4
        notes = CH[name] + [CH[name][0] + 12]
        bright = 900 if t0 < 6 else (1600 if t0 < 13 else (2400 if t0 < 20 else 4200))
        g = 0.05 if t0 < 6 else (0.07 if t0 < 13 else (0.09 if t0 < 20 else 0.12))
        for m in notes:
            s = strings_note(m + 12, d, bright) * env(int(d * SR), 0.25 if t0 < 20 else 0.03, 0.5)
            verb.add(s, t0, g, pan=rng.uniform(-0.6, 0.6))
    # high violins on drop
    for t0, m in [(20, 74), (22, 74), (24, 72), (26, 73)]:
        d = 2.2 if t0 < 26 else 1.2
        s = strings_note(m + 12, d, 6000) * env(int(d * SR), 0.05, 0.4)
        verb.add(s, t0, 0.06, -0.3)
        verb.add(s, t0, 0.06, 0.3)

    # ---- tense pulse: 8th-note sub pulse 0-13, swelling
    for i in range(int(13 / (BEAT / 2))):
        t0 = i * BEAT / 2
        root = CH[chord_at(t0)][0] - 12
        s = lp(saw(mtof(root), 0.24), 380 + 60 * t0) * env(int(0.24 * SR), 0.004, 0.12)
        s += np.sin(2 * np.pi * mtof(root - 12) * tt(0.24)) * env(int(0.24 * SR), 0.004, 0.12) * 0.7
        g = 0.12 + 0.18 * min(t0 / 13, 1)
        music.add(s, t0, g)
    # ticking clock 0-6
    for i in range(12 * 2):
        t0 = i * BEAT / 2
        c = hp(noise(0.02), 5000) * expdec(int(0.02 * SR), 0.003)
        sfx.add(c, t0, 0.18, pan=0.4 if i % 2 else -0.4)

    # ---- staccato string ostinato 6-20 (16ths)
    pat = [0, 0, 12, 0, 0, 12, 0, 7, 0, 0, 12, 0, 3, 0, 7, 12]
    for i in range(int((20 - 6) / (BEAT / 4))):
        t0 = 6 + i * BEAT / 4
        if 19.75 <= t0 < 20:
            continue
        root = CH[chord_at(t0)][0]
        m = root + pat[i % 16]
        dens = 1 if t0 >= 13 else (i % 2 == 0)
        if not dens:
            continue
        s = strings_note(m, 0.11, 3200, vib=False) * env(int(0.11 * SR), 0.003, 0.06)
        g = 0.07 + 0.06 * (t0 - 6) / 14
        music.add(s, t0, g, pan=-0.35 if i % 2 else 0.35)

    # ---- blueprint arp plucks 6-13
    arp = [0, 3, 7, 12, 15, 12, 7, 3]
    for i in range(int(7 / (BEAT / 4))):
        t0 = 6 + i * BEAT / 4
        root = CH[chord_at(t0)][0] + 12
        s = pluck(root + arp[i % 8])
        verb.add(s, t0, 0.05, pan=np.sin(i * 0.7) * 0.7)

    # ---- drums
    kicks = []
    # heartbeat kicks scene 2 (on 1 and 3), scene 3 every beat
    for i in range(int((20 - 6) / BEAT)):
        t0 = 6 + i * BEAT
        if t0 < 13 and i % 2:
            continue
        if t0 >= 19.5:
            continue
        drums.add(kick(), t0, 0.55 if t0 < 13 else 0.7)
        kicks.append(t0)
    # taiko hits on bar downbeats scene 2/3
    for t0 in np.arange(6, 19.5, 2.0):
        verb.add(tom(80), t0 + 1.5, 0.35, -0.2)
        verb.add(tom(110), t0 + 1.75, 0.3, 0.2)
    # snare backbeat from 14
    for t0 in np.arange(14 + BEAT, 18, 2 * BEAT):
        verb.add(snare(), t0, 0.35)
    # snare roll accelerating 18 -> 19.75
    t0 = 18.0
    step = BEAT / 2
    k = 0
    while t0 < 19.75:
        verb.add(snare(), t0, 0.15 + 0.3 * (t0 - 18) / 1.75, pan=0.15 if k % 2 else -0.15)
        t0 += step
        k += 1
        if t0 >= 18.5:
            step = BEAT / 4
        if t0 >= 19.0:
            step = BEAT / 8
    # hats scene 3 (8ths) and drop (16ths)
    for t0 in np.arange(13, 19.5, BEAT / 2):
        drums.add(hat(), t0 + BEAT / 4, 0.25, 0.3)
    for i, t0 in enumerate(np.arange(20, 27, BEAT / 4)):
        drums.add(hat(i % 8 == 6), t0, 0.22 if i % 2 else 0.32, 0.25)

    # DROP drums: half-time hybrid groove 20-27
    groove_k = [0, 0.75, 1.5, 2.25, 2.5, 3.5]  # in beats inside a 4-beat bar
    for bar in range(4):
        b0 = 20 + bar * 4 * BEAT
        for gk in groove_k:
            t0 = b0 + gk * BEAT
            if t0 < 27:
                drums.add(kick(big=True), t0, 0.85)
                kicks.append(t0)
        for sn in (1, 3):
            t0 = b0 + sn * BEAT
            if t0 < 27:
                verb.add(snare(big=True), t0, 0.6)
                drums.add(snare(big=True), t0, 0.35)
    # toms fill into final hit
    for i, t0 in enumerate(np.arange(26.0, 27.0, BEAT / 4)):
        verb.add(tom(130 - i * 9), t0, 0.45, pan=-0.5 + i * 0.14)

    # ---- drop: reese bass + braams
    for t0 in np.arange(20, 27, BEAT / 2):
        root = CH[chord_at(t0)][0] - 12
        d = BEAT / 2
        music.add(reese(root, d), t0, 0.32)
    for t0 in (20.0, 22.0, 24.0, 26.0):
        name = chord_at(t0)
        r = CH[name][0] - 12
        dd = 1.9 if t0 < 26 else 1.0
        verb.add(braam([r, r + 7, r + 12], dd), t0, 0.22)

    # ---- FINAL HIT at 27: D power chord + boom + cymbal, long tail
    hit = np.zeros(int(3 * SR))
    for m in (26, 38, 45, 50, 57, 62, 69, 74):
        hit += supersaw(mtof(m), 3.0, 5, 15)
    hit = lp(np.tanh(hit * 1.2), 3000) * expdec(len(hit), 0.9) * env(len(hit), 0.003, 0.6)
    verb.add(hit, 27.0, 0.35)
    drums.add(kick(big=True), 27.0, 1.0)
    kicks.append(27.0)

    duck = duck_curve(kicks, 0.55)
    music.L *= duck
    music.R *= duck

    # ---------------------------------------------------------------- SFX
    # jet engine roar scene 1 (swelling), cut by flash at 6
    jd = 6.6
    n = int(jd * SR)
    x = np.linspace(0, 1, n)
    rumble = lp(noise(jd), 220, 4) * 1.8
    roar = bp(noise(jd), 500, 2500) * 0.6
    whine_f = 1150 * (1 + 0.12 * x) * (1 + 0.003 * np.sin(2 * np.pi * 7 * tt(jd)))
    whine = (np.sin(2 * np.pi * np.cumsum(whine_f) / SR) * 0.15 +
             np.sin(2 * np.pi * np.cumsum(whine_f * 2.03) / SR) * 0.06)
    jet = (rumble + roar + whine) * (0.25 + 0.75 * x ** 1.5) * env(n, 0.6, 0.5)
    sfx.add(jet, 0.0, 0.42, pan=np.sin(np.linspace(0, 3, n)) * 0.2)
    # gate ambience scene 3 + engine spool on the dolly
    gd = 7.0
    n = int(gd * SR)
    amb = lp(noise(gd), 300, 2) * 0.8 + bp(noise(gd), 1800, 3200) * 0.2
    sfx.add(amb * env(n, 0.3, 0.3), 13.0, 0.25)
    # cockpit wind / airflow scene 4
    wd = 7.2
    n = int(wd * SR)
    wfc = 700 + 500 * np.sin(np.linspace(0, 9, n)) ** 2
    wind = sweep_filter(noise(wd), wfc, 'band', 0.6)
    sfx.add(wind * env(n, 0.05, 0.4) / (np.abs(wind).max() + 1e-9), 20.0, 0.25,
            pan=np.sin(np.linspace(0, 5, n)) * 0.5)

    # transition whooshes (peak lands on the cut)
    for tc, d, g in [(6.0, 0.9, 0.55), (13.0, 0.8, 0.5), (9.0, 0.45, 0.25),
                     (10.5, 0.45, 0.25), (11.5, 0.45, 0.25), (17.5, 0.6, 0.3),
                     (27.0, 0.7, 0.45)]:
        sfx.add(whoosh(d, True, 0.85), tc - d * 0.85, g, pan=np.linspace(-0.7, 0.7, int(d * SR)))
    # windshield zoom: big riser-whoosh 19 -> 20
    sfx.add(whoosh(1.0, True, 0.97), 19.0, 0.6)
    verb.add(reverse_cymbal(1.6), 18.4, 0.55)
    # build risers
    verb.add(riser(7.0), 13.0, 0.28)
    verb.add(riser(3.0, 200, 6000), 3.0, 0.12)
    # booms on text reveals / impacts
    for tb, g in [(2.0, 0.7), (6.0, 0.6), (8.0, 0.7), (13.0, 0.55), (15.0, 0.7),
                  (20.0, 1.0), (21.0, 0.6), (27.0, 1.0), (28.0, 0.5)]:
        verb.add(boom(), tb, g * 0.6)
        drums.add(boom(), tb, g * 0.5)
    # smaller word impacts
    for tb in (2.5, 3.0, 8.5, 15.5, 21.5):
        verb.add(tom(70), tb, 0.35)
    # HUD blips scene 2
    for tb in (8.5, 9.5, 10.5, 11.0, 12.0):
        sfx.add(beep(2200, 0.05), tb, 0.25, 0.5)
        sfx.add(beep(3300, 0.05), tb + 0.06, 0.2, 0.5)
    # glitch bursts at the match cut
    for tg in np.arange(12.55, 13.05, 0.07):
        g = np.sign(noise(0.04)) * (rng.random() * 0.5 + 0.2)
        g = np.repeat(g[::12], 12)[:int(0.04 * SR)]
        sfx.add(bp(g, 300, 6000), tg, 0.18, pan=rng.uniform(-0.8, 0.8))
    # cockpit beeps / autopilot chime scene 4
    for tb in (22.25, 22.5):
        sfx.add(beep(1200, 0.12), tb, 0.35, -0.3)
    for tb, f in ((24.75, 880), (24.95, 1320)):
        sfx.add(beep(f, 0.18), tb, 0.3, 0.3)
    # logo shimmer + sparkle
    verb.add(shimmer(2.6), 27.3, 0.18)

    # ---------------------------------------------------------------- mix
    ir = make_ir()
    wet = reverb(verb.stereo(), ir, 0.5)
    mix = music.stereo() + wet + drums.stereo() * 1.0 + sfx.stereo()
    # gentle bus glue + soft clip limiter
    mix = hp(mix.T, 25).T
    pk = np.abs(mix).max()
    mix = mix / pk * 1.6
    mix = np.tanh(mix) / np.tanh(1.6)
    # short fade at the very end
    f = int(0.25 * SR)
    mix[-f:] *= np.linspace(1, 0, f)[:, None]
    return (mix * 0.89).astype(np.float32)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'soundtrack.wav'
    wavfile.write(out, SR, build())
    print('wrote', out)
