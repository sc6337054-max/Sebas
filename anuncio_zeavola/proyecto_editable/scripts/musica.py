"""Música original (sintetizada por código, sin muestras de terceros): pop comercial minimalista.

115 BPM, La mayor. Batería suave, bajo ligero, acordes pulsados, pad y melodía tipo campana.
Estructura: intro (0-3 s) · caída (3-4 s) · entrada en la revelación (4 s) · groove · resolución final.
Uso: python3 musica.py salida.wav
"""
import sys

import numpy as np
import soundfile as sf

SR = 48000
DUR = 20.0
BPM = 115.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT
T0 = 4.0 - 2 * BAR            # un compás fuerte cae exactamente en 4,0 s
N = int(SR * DUR)
rng = np.random.default_rng(1234)


def note_hz(n):
    return 440.0 * 2 ** ((n - 69) / 12)


A, B_, Cs, D, E, Fs, Gs = 57, 59, 61, 62, 64, 66, 68   # La3 ...
CHORDS = {  # notas MIDI (tríadas en posición cerrada, registro medio)
    "A": [57, 61, 64, 69], "E": [56, 59, 64, 68], "F#m": [57, 61, 66, 69], "D": [57, 62, 66, 69],
}
ROOT = {"A": 45, "E": 40, "F#m": 42, "D": 38}
PROG = ["A", "E", "A", "E", "F#m", "D", "A", "E", "D", "A"]   # compases desde T0


def env_adsr(n, a, d, s, r, sus_len):
    a, d, r = int(a * SR), int(d * SR), int(r * SR)
    sl = max(int(sus_len * SR), 0)
    e = np.concatenate([np.linspace(0, 1, max(a, 1)), np.linspace(1, s, max(d, 1)), np.full(sl, s),
                        np.linspace(s, 0, max(r, 1))])
    return e[:n] if len(e) >= n else np.pad(e, (0, n - len(e)))


def add(buf, sig, t, gain=1.0, pan=0.0):
    i = int(t * SR)
    if i >= N or i + len(sig) <= 0:
        return
    j0 = max(0, -i)
    sig = sig[j0:]
    i = max(i, 0)
    m = min(len(sig), N - i)
    l = np.cos((pan + 1) * np.pi / 4)
    r = np.sin((pan + 1) * np.pi / 4)
    buf[0, i:i + m] += sig[:m] * gain * l * 1.414
    buf[1, i:i + m] += sig[:m] * gain * r * 1.414


def lp1(x, fc):
    a = np.exp(-2 * np.pi * fc / SR)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc = (1 - a) * x[i] + a * acc
        y[i] = acc
    return y


def lp_fast(x, fc):
    # filtro paso bajo por FFT (suave)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    H = 1 / np.sqrt(1 + (f / fc) ** 4)
    return np.fft.irfft(X * H, len(x))


def hp_fast(x, fc):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    H = (f / fc) ** 2 / np.sqrt(1 + (f / fc) ** 4)
    return np.fft.irfft(X * H, len(x))


def saw(freq, n, detune=0.0):
    t = np.arange(n) / SR
    ph = (freq * (1 + detune)) * t + rng.random()
    return 2 * (ph % 1.0) - 1


# ------------------------------------------------------------------ instrumentos
def kick():
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    f = 45 + 85 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) * np.exp(-t * 9)
    click = rng.standard_normal(n) * np.exp(-t * 400) * 0.15
    return (s + click) * 0.9


def clap():
    n = int(0.3 * SR)
    t = np.arange(n) / SR
    nz = rng.standard_normal(n)
    nz = hp_fast(lp_fast(nz, 6000), 900)
    e = np.exp(-t * 22) + 0.6 * np.exp(-((t - 0.012) * 300) ** 2) + 0.5 * np.exp(-((t - 0.024) * 300) ** 2)
    return nz * e * 0.35


def hat(open_=False):
    n = int((0.16 if open_ else 0.05) * SR)
    t = np.arange(n) / SR
    nz = hp_fast(rng.standard_normal(n), 7000)
    return nz * np.exp(-t * (18 if open_ else 70)) * 0.18


def pluck(midi, dur, bright=1.0):
    n = int((dur + 0.4) * SR)
    f = note_hz(midi)
    s = 0.5 * saw(f, n, 0.003) + 0.5 * saw(f, n, -0.004)
    t = np.arange(n) / SR
    # filtro con envolvente aproximado: mezcla de versión brillante y apagada
    bright_s = lp_fast(s, 3500 * bright)
    dull = lp_fast(s, 700)
    k = np.exp(-t * 14)
    out = bright_s * k + dull * (1 - k)
    return out * env_adsr(n, 0.004, 0.18, 0.35, 0.25, dur - 0.2)


def pad(midis, dur):
    n = int((dur + 0.8) * SR)
    s = np.zeros(n)
    for m in midis:
        for d in (-0.006, 0.0, 0.007):
            s += saw(note_hz(m), n, d)
    s = lp_fast(s / (len(midis) * 3), 1400)
    return s * env_adsr(n, 0.35, 0.3, 0.8, 0.7, dur - 0.6)


def bass(midi, dur):
    n = int((dur + 0.08) * SR)
    t = np.arange(n) / SR
    f = note_hz(midi)
    s = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t) + 0.12 * lp_fast(saw(f, n), 900)
    return s * env_adsr(n, 0.005, 0.08, 0.7, 0.06, dur - 0.1) * 0.55


def bell(midi, dur):
    n = int((dur + 1.2) * SR)
    t = np.arange(n) / SR
    f = note_hz(midi)
    s = (np.sin(2 * np.pi * f * t) * np.exp(-t * 3.2) + 0.35 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 6) +
         0.12 * np.sin(2 * np.pi * 3.01 * f * t) * np.exp(-t * 9) + 0.05 * np.sin(2 * np.pi * 4.2 * f * t) * np.exp(-t * 14))
    return s * np.minimum(t / 0.003, 1) * 0.5


def riser(dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    nz = rng.standard_normal(n)
    # barrido: mezcla progresiva de versión aguda
    lo, hi = lp_fast(nz, 900), hp_fast(nz, 2500)
    u = t / dur
    s = lo * (1 - u) + hi * u
    return s * (u ** 2) * 0.22


def reverb(x, sec=1.6, mix=0.18):
    n = int(sec * SR)
    t = np.arange(n) / SR
    out = np.zeros_like(x)
    for ch in range(2):
        ir = rng.standard_normal(n) * np.exp(-t * 6.9 / sec)
        ir = lp_fast(ir, 5000)
        ir /= np.sqrt(np.sum(ir ** 2))
        y = np.fft.irfft(np.fft.rfft(x[ch], len(x[ch]) + n) * np.fft.rfft(ir, len(x[ch]) + n))
        out[ch] = y[:len(x[ch])]
    return x * (1 - mix) + out * mix


# ------------------------------------------------------------------ arreglo
def section_gain(t):
    """Volumen por sección: intro suave, caída en 3-4 s, completo desde 4 s."""
    if t < 3.0:
        return 0.75
    if t < 4.0:
        return 0.28
    return 1.0


def build():
    drums = np.zeros((2, N))
    harm = np.zeros((2, N))
    low = np.zeros((2, N))
    mel = np.zeros((2, N))
    fx = np.zeros((2, N))
    for b, ch in enumerate(PROG):
        tb = T0 + b * BAR
        full = tb >= 3.9
        intro = tb < 3.0
        # batería
        for k in range(4):
            tk = tb + k * BEAT
            if 3.0 <= tk < 4.0 or tk >= 19.6:
                continue
            if full or k in (0, 2):
                add(drums, kick(), tk, 0.85 if full else 0.6)
            if k in (1, 3) and (full or tb > 1.5):
                add(drums, clap(), tk, 0.7 if full else 0.45, 0.05)
            for e8 in range(2):
                th = tk + e8 * BEAT / 2
                if 3.0 <= th < 4.0 or th >= 19.6:
                    continue
                add(drums, hat(open_=(e8 == 1 and full)), th, 0.9 if e8 else 0.55, 0.3)
            if full:
                for s16 in (1, 3):
                    th = tk + s16 * BEAT / 4
                    if th < 19.6:
                        add(drums, hat(), th, 0.28, -0.3)
        # bajo: corcheas con "sidechain"
        for e8 in range(8):
            te = tb + e8 * BEAT / 2
            if 3.0 <= te < 4.0 or te >= 19.7:
                continue
            m = ROOT[ch] + (12 if e8 in (3, 7) else 0)
            add(low, bass(m, BEAT / 2 * 0.9), te + 0.03, 0.9 if full else 0.55)
        # acordes pulsados (a contratiempo) + pad
        for k in range(4):
            tc = tb + k * BEAT + BEAT / 2
            if 3.0 <= tc < 4.0 or tc >= 19.7:
                continue
            for i, m in enumerate(CHORDS[ch]):
                add(harm, pluck(m + 12, 0.18, 1.0 if full else 0.7), tc, 0.11, -0.4 + 0.27 * i)
        add(harm, pad([m for m in CHORDS[ch]], BAR), tb, 0.10 if full else 0.07)
    # melodía (motivo alegre, desde la revelación)
    motif = [  # (corchea, nota)
        [(0, 76), (2, 73), (3, 76), (4, 78), (6, 76)],
        [(0, 75), (2, 71), (3, 75), (4, 76), (6, 80)],
    ]
    for b in range(2, 10):
        tb = T0 + b * BAR
        ph = motif[(b - 2) % 2]
        if b == 9:
            ph = [(0, 81)]
        if b in (4, 5):   # variación sobre F#m - D
            ph = [(0, 78), (2, 76), (3, 73), (4, 74), (6, 73)] if b == 4 else [(0, 74), (2, 76), (4, 78), (6, 81)]
        for e8, m in ph:
            add(mel, bell(m, BEAT / 2), tb + e8 * BEAT / 2, 0.16, 0.15)
    # gancho inicial (0-3 s): campanita suave
    for i, (tt, m) in enumerate([(0.0, 81), (0.26, 76), (1.92, 80), (2.18, 76)]):
        add(mel, bell(m, 0.2), tt, 0.10, -0.1)
    # efectos musicales
    add(fx, riser(1.0), 3.0, 0.55)
    imp = kick() * 1.2 + lp_fast(rng.standard_normal(len(kick())), 300) * np.exp(-np.arange(len(kick())) / SR * 10) * 0.4
    add(fx, imp, 4.0, 0.7)
    # mezcla por sección
    t = np.arange(N) / SR
    g = np.vectorize(section_gain)(np.round(t, 2))
    g = lp1(g, 12)          # transiciones suaves
    # en la caída, apagar también lo agudo de la armonía
    mix = drums + harm * 1.0 + low + mel
    mix = mix * g
    mix = reverb(mix + fx * 0.0, 1.5, 0.16) + fx
    # final: acorde suena y se desvanece
    fade = np.clip((20.0 - t) / 0.35, 0, 1)
    mix *= fade
    mix /= np.max(np.abs(mix)) + 1e-9
    return (mix * 0.89).T.astype(np.float32)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "musica.wav"
    sf.write(out, build(), SR, subtype="PCM_24")
    print("ok", out)
