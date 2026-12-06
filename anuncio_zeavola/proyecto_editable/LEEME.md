# Proyecto editable — Anuncio ZEAVOLA (20 s, 9:16)

Todo el anuncio se genera por código, con herramientas gratuitas y locales, sin APIs de pago
y sin recursos de terceros (salvo la tipografía Montserrat y el modelo de voz Kokoro, ambos con
licencia que permite el uso comercial).

## Estructura

| Ruta | Qué es |
|---|---|
| `scripts/escena.py` | Habitación (suelo de madera clara, paredes blancas cálidas, ventana con cortinas, luz solar desde la izquierda), alfombrilla 30 × 50 cm con cuadros verde/crema, comederos de acero, croquetas. |
| `scripts/gato.py` | Gato naranja y blanco: malla por SDF + marching cubes, esqueleto, pesos, pelaje atigrado, pelo (partículas), ojos, párpados, orejas, respiración, IK de patas y cabeza. |
| `scripts/mano.py` | Mano humana (pinza / agarre) con manga de punto. |
| `scripts/animacion.py` | Trayectorias, simulación de pisadas (apoyo/balanceo, frenada y pasos de asentamiento), física de croquetas. |
| `scripts/historia.py` | Guion fotograma a fotograma (600 fotogramas): gato, manos, alfombrilla, comederos, croquetas y cámara de cada plano. |
| `scripts/render.py` | Render con Blender/Cycles (`--frames`, `--pct`, `--spp`, `--variant antes`, `--save-blend`). |
| `scripts/voz.py` | Voz en off (Kokoro-82M, voz `ef_dora`, español). |
| `scripts/musica.py` | Música original sintetizada (115 BPM, La mayor). |
| `scripts/mezcla.py` | Efectos de sonido sincronizados con la animación y mezcla (voz, música con *ducking*, efectos). |
| `scripts/componer.py` | Escalado a 1080 × 1920, barrido, pantalla dividida, textos, subtítulos y exportación H.264/AAC. |
| `scripts/portada.py` | Portada 1080 × 1920 (fotograma 300 + rótulos). |
| `blender/escena_zeavola.blend` | Escena de Blender lista para abrir y editar (estado del fotograma 0). |
| `audio/` | Pistas: frases de voz, `musica.wav`, `efectos.wav`, `voz_pista.wav`, `mezcla_final.wav`, `tiempos.json`. |
| `fuentes/` | Montserrat (OFL) y su licencia. |

## Cómo regenerar

Requisitos (gratuitos): Python 3.13, `pip install bpy==5.3.0 scikit-image scipy numpy pillow soundfile kokoro-onnx`,
FFmpeg, y para la voz los ficheros `kokoro-v1.0.onnx` y `voices-v1.0.bin`
(publicados en GitHub por thewh1teagle/kokoro-onnx, licencia Apache-2.0).

```bash
cd scripts
# 1) render (≈ 6-7 h en 4 núcleos de CPU sin GPU; ~25-50 s por fotograma)
python3 render.py --variant antes --frames 420-449 --out ../render/antes --pct 67 --spp 16 --nohair --border
python3 render.py --frames 0-599 --out ../render/principal --pct 67 --spp 16
# 2) audio
python3 voz.py RUTA_MODELOS ../audio
python3 musica.py ../audio/musica.wav
python3 mezcla.py ../audio
ffmpeg -i ../audio/mezcla_previa.wav -af "volume=7.3dB,alimiter=limit=0.82:attack=3:release=60:level=false" -c:a pcm_s24le ../audio/mezcla_final.wav
# 3) composición y exportación
python3 componer.py --frames ../render/principal --antes ../render/antes --audio ../audio/mezcla_final.wav \
    --font ../fuentes/Montserrat.ttf --out ../../anuncio_zeavola_20s.mp4
python3 portada.py --frame ../render/principal/0300.png --font ../fuentes/Montserrat.ttf --out ../../portada.png
```

Para una previsualización rápida: `python3 render.py --frames 0-599 --pct 14 --spp 3 --nohair --out prev`.

Los textos en pantalla y los tiempos de los subtítulos están al principio de `componer.py`
(`SUBS` y `TITULOS`); los tiempos de la voz, en `mezcla.py` (`VOZ_T`).

## Licencias de los recursos

- Geometría, materiales, animación, música y efectos: creados por código en este proyecto.
- Voz: Kokoro-82M (Apache-2.0) — uso comercial permitido.
- Tipografía: Montserrat (SIL Open Font License 1.1) — uso comercial permitido.
- Blender (GPL): la licencia no afecta a las imágenes renderizadas.
