#!/usr/bin/env bash
# Monta el anuncio de café de 20 s a partir de los 4 clips generados.
# Uso:
#   ./montaje.sh e1.mp4 e2.mp4 e3.mp4 e4.mp4 --marca "MARCA" \
#     [--logo logo.png] [--musica musica.mp3] [--ambiente cafeteria.mp3] \
#     [--eslogan "Tu pausa, tu café"] [-o salida.mp4]
set -euo pipefail

usage() { sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }

CLIPS=() MARCA="" LOGO="" MUSICA="" AMBIENTE="" SALIDA="anuncio_cafe_20s.mp4"
ESLOGAN="Tu pausa, tu café"
FUENTE_ESLOGAN="/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"
FUENTE_MARCA="/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --marca) MARCA="$2"; shift 2 ;;
    --logo) LOGO="$2"; shift 2 ;;
    --musica) MUSICA="$2"; shift 2 ;;
    --ambiente) AMBIENTE="$2"; shift 2 ;;
    --eslogan) ESLOGAN="$2"; shift 2 ;;
    --fuente-eslogan) FUENTE_ESLOGAN="$2"; shift 2 ;;
    --fuente-marca) FUENTE_MARCA="$2"; shift 2 ;;
    -o) SALIDA="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) CLIPS+=("$1"); shift ;;
  esac
done
[[ ${#CLIPS[@]} -eq 4 ]] || { echo "Hacen falta exactamente 4 clips." >&2; usage; }
[[ -n "$MARCA" ]] || { echo "Falta --marca." >&2; usage; }

DUR=(4 5 5 6)      # 0-4, 4-9, 9-14, 14-20 s
T_ESLOGAN=15       # entra "Tu pausa, tu café"
T_MARCA=17         # entra la marca / logotipo
TOTAL=20

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
printf '%s' "$ESLOGAN" > "$TMP/eslogan.txt"
printf '%s' "$MARCA"   > "$TMP/marca.txt"

IN=() F=""
for i in 0 1 2 3; do
  IN+=(-i "${CLIPS[$i]}")
  F+="[$i:v]trim=0:${DUR[$i]},setpts=PTS-STARTPTS,scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,fps=24,setsar=1,format=yuv420p[v$i];"
done
F+="[v0][v1][v2][v3]concat=n=4:v=1:a=0[cat];"
# Gradación cálida (ámbar/cobre), grano suave y viñeta ligera.
F+="[cat]colorbalance=rs=.05:gs=.01:bs=-.05:rm=.03:bm=-.03:rh=.02:bh=-.02,eq=saturation=0.92:contrast=1.04,noise=alls=7:allf=t,vignette=PI/6[g];"

fade_in() { echo "if(lt(t,$1),0,if(lt(t,$1+1),t-$1,1))"; }
TXT="fontcolor=0xF3E6D3:shadowcolor=black@0.45:shadowx=2:shadowy=2:x=(w-text_w)/2"
F+="[g]drawtext=fontfile=$FUENTE_ESLOGAN:textfile=$TMP/eslogan.txt:fontsize=84:$TXT:y=h*0.20:alpha='$(fade_in $T_ESLOGAN)',"
F+="drawtext=fontfile=$FUENTE_MARCA:textfile=$TMP/marca.txt:fontsize=52:$TXT:y=h*0.20+120:alpha='$(fade_in $T_MARCA)'"

N=4
if [[ -n "$LOGO" ]]; then
  IN+=(-loop 1 -t $TOTAL -i "$LOGO")
  F+="[t];[$N:v]format=rgba,scale=-1:110,fade=in:st=$T_MARCA:d=1:alpha=1[lg];"
  F+="[t][lg]overlay=(W-w)/2:H*0.20+200:shortest=1"
  N=$((N+1))
fi
F+=",fade=t=out:st=$((TOTAL-1)):d=1,format=yuv420p[vout];"

# Audio: música cálida + ambiente de cafetería muy tenue; silencio si no se aporta nada.
AUD=()
if [[ -n "$MUSICA" ]]; then
  IN+=(-i "$MUSICA")
  F+="[$N:a]atrim=0:$TOTAL,asetpts=PTS-STARTPTS,afade=t=in:d=0.6,volume=0.9[mus];"
  AUD+=("[mus]"); N=$((N+1))
fi
if [[ -n "$AMBIENTE" ]]; then
  IN+=(-i "$AMBIENTE")
  F+="[$N:a]atrim=0:$TOTAL,asetpts=PTS-STARTPTS,volume=0.13[amb];"
  AUD+=("[amb]"); N=$((N+1))
fi
if [[ ${#AUD[@]} -eq 0 ]]; then
  F+="anullsrc=r=48000:cl=stereo,atrim=0:$TOTAL[mix];"
elif [[ ${#AUD[@]} -eq 1 ]]; then
  F+="${AUD[0]}anull[mix];"
else
  F+="${AUD[0]}${AUD[1]}amix=inputs=2:duration=longest:normalize=0[mix];"
fi
F+="[mix]apad,atrim=0:$TOTAL,afade=t=out:st=$((TOTAL-2)):d=2,aresample=48000[aout]"

ffmpeg -hide_banner -y "${IN[@]}" -filter_complex "$F" \
  -map "[vout]" -map "[aout]" -t $TOTAL -r 24 \
  -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p \
  -c:a aac -b:a 192k -movflags +faststart "$SALIDA"

echo "Listo: $SALIDA"
