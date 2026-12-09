# Anuncio de café · 20 s · "Tu pausa, tu café"

**Formato:** 16:9 · 1920×1080 · 24 fps · aspecto cinematográfico
**Estética:** luz ámbar de mañana por ventana, vapor visible, grano de película suave,
paleta tierra (marrón, crema, cobre), poca profundidad de campo, cámara en mano muy sutil.
**Ritmo:** pausado y sensorial; cortes directos; fundido final a negro.
**Audio:** guitarra acústica + piano cálidos, sin voz; ambiente real de cafetería muy tenue.

> Los clips se generan **sin texto ni logotipos**. "Tu pausa, tu café", el nombre de la marca
> y el logotipo real se añaden en el montaje (`montaje.sh`), así no hay texto deformado
> ni logotipos inventados.

## Desglose

| # | Tiempo | Duración | Plano | Sonido |
|---|--------|----------|-------|--------|
| 1 | 0–4 s | 4 s | Macro: granos tostados cayendo a cámara lenta sobre madera oscura | Crepitar tenue del tueste |
| 2 | 4–9 s | 5 s | Barista vierte leche vaporizada, se forma una roseta, sube el vapor | Leche suave al verterse |
| 3 | 9–14 s | 5 s | Manos con la taza junto a la ventana; vapor que se disuelve en la luz; primer sorbo, ojos que se cierran | Respiración relajada, música |
| 4 | 14–20 s | 6 s | Plano general de cafetería, clientes desenfocados, taza en primer plano | Ambiente de cafetería tenue |

**Gráficos (escena 4):** "Tu pausa, tu café" entra con fundido a los 15 s; nombre de marca
(y logotipo, si se aporta) a los 17 s; fundido a negro de imagen y audio en el último segundo.

## Prompts de generación (vídeo, 16:9)

Escritos en inglés porque los modelos de vídeo los siguen con más precisión.

### Escena 1 — granos (4 s)
Extreme macro close-up, slow motion: freshly roasted dark-brown coffee beans tumble and fall
onto a dark oiled walnut wooden surface, bouncing gently and scattering. Warm amber morning
light rakes in from a window on the left, catching the oily sheen on the beans; faint wisps of
roasting smoke drift through the light beam. Very shallow depth of field, creamy bokeh
background in copper and brown tones. Subtle handheld camera breathing. Cinematic 35mm look,
soft film grain, earthy color palette of brown, cream and copper, warm and cozy mood.
No text, no logos.

### Escena 2 — roseta (5 s)
Close-up of a barista's hands pouring silky steamed milk from a stainless steel pitcher into an
earthenware ceramic cup of espresso; the milk flows smoothly and forms a delicate rosetta latte
art pattern on the crema; gentle steam rises and curls through warm amber window light. Shallow
depth of field, soft bokeh of a cozy café behind. Subtle handheld camera movement, slow and
sensorial pacing. Cinematic 35mm film look, soft film grain, earthy palette of brown, cream and
copper. No text, no logos.

### Escena 3 — primer sorbo (5 s)
Two hands cradle a steaming ceramic cup of latte with rosetta art beside a sunlit window; warm
amber morning light streams in and the rising steam dissolves into the glowing light beam. The
camera gently tilts up to a close-up of a person in a cream knit sweater taking the first sip;
their eyes slowly close in quiet satisfaction and a soft relaxed exhale. Very shallow depth of
field, subtle handheld camera, natural skin tones. Cinematic 35mm film look, soft film grain,
earthy palette of brown, cream and copper, warm intimate mood. No text, no logos.

### Escena 4 — cafetería y cierre (6 s)
Wide establishing shot of a cozy warm café in the morning: a steaming ceramic cup of latte with
rosetta art sits in sharp focus in the foreground on a dark wooden table near a large window; in
the soft blurred background, a few customers chat and read, a barista works behind a wooden
counter, warm pendant lights and amber sunlight through the window. Very shallow depth of field,
slow subtle handheld push-in toward the cup. Cinematic 35mm film look, soft film grain, earthy
palette of brown, cream and copper. Leave calm negative space in the upper area of the frame.
No text, no logos, no signage, no letters.

## Montaje

```bash
./montaje.sh escena1.mp4 escena2.mp4 escena3.mp4 escena4.mp4 \
  --marca "NOMBRE DE LA MARCA" [--logo logo.png] [--musica musica.mp3] [--ambiente cafeteria.mp3] \
  [-o anuncio_cafe_20s.mp4]
```

El script recorta cada clip a su duración (4/5/5/6 s), lo normaliza a 1920×1080 a 24 fps,
aplica una gradación cálida y grano suave, une las escenas por corte directo, superpone el
texto y la marca en la escena 4, mezcla música y ambiente (−18 dB aprox.) y hace el fundido
final a negro.
