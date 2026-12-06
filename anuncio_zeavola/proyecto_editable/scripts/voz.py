"""Voz en off con Kokoro-82M (Apache-2.0), voz 'ef_dora' (femenina, español; fonemizador espeak-ng 'es' = castellano).

Uso: python3 voz.py MODELOS_DIR SALIDA_DIR
Genera una pista WAV por frase y un JSON con duraciones.
"""
import json
import sys

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

# Correcciones de pronunciación (IPA de espeak): "Amazon" se pronuncia /ˈamaθon/ en España
FONEMAS = {"v5": "enkwˈentɾala en ˈamaθon."}

FRASES = [
    ("v1", "¿Tu mascota deja todo perdido cada vez que come?", 1.0),
    ("v2", "Descubre esta alfombrilla para su rincón de comida.", 1.0),
    ("v3", "Ayuda a mantener su espacio más organizado...", 1.0),
    ("v4", "y con mucho más estilo.", 1.0),
    ("v5", "Encuéntrala en Amazon.", 1.05),   # fonemas corregidos abajo (acento en "Ámazon")
    ("v6", "Tienes el enlace en el perfil.", 1.12),
]


def trim(x, sr, thr=0.004):
    idx = np.where(np.abs(x) > thr)[0]
    a = max(idx[0] - int(0.02 * sr), 0)
    b = min(idx[-1] + int(0.06 * sr), len(x))
    return x[a:b]


def main(mdir, out):
    k = Kokoro(f"{mdir}/kokoro-v1.0.onnx", f"{mdir}/voices-v1.0.bin")
    info = {}
    for key, txt, spd in FRASES:
        if key in FONEMAS:
            s, sr = k.create(FONEMAS[key], voice="ef_dora", speed=spd, lang="es", is_phonemes=True)
        else:
            s, sr = k.create(txt, voice="ef_dora", speed=spd, lang="es")
        s = trim(np.asarray(s, np.float32), sr)
        sf.write(f"{out}/{key}.wav", s, sr)
        info[key] = {"texto": txt, "dur": len(s) / sr, "sr": sr}
        print(key, round(len(s) / sr, 2), txt)
    json.dump(info, open(f"{out}/voz.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
