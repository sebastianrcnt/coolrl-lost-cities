# Sourced on the host by the CUDA trainer and VJP checker.
depth=${BIDI_DEPTH:-2}
repeat=${BIDI_REPEAT:-1}
width=${BIDI_WIDTH:-64}
ff=${BIDI_FFN:-64}
variable=${BIDI_VARIABLE:-0}
mix=${BIDI_MIX:-0}
norm=${BIDI_NORM:-0}
if ! [[ $norm =~ ^[012]$ && ( $norm == 0 || ( $mix == 0 && $variable == 0 ) ) ]]; then
  echo "BIDI_NORM must be 0, 1 or 2. Pre-norm requires BIDI_MIX=0 and BIDI_VARIABLE=0." >&2
  exit 2
fi
[[ ${BIDI_STATS:-0} =~ ^[01]$ ]] || exit 2
[[ $mix =~ ^[012]$ && ( $mix == 0 || $variable == 0 ) ]] || exit 2
if ! [[ $depth =~ ^[1-8]$ && $repeat =~ ^[1-6]$ && $width =~ ^(64|128)$ &&
        $ff =~ ^(64|128|256|512)$ && $variable =~ ^[01]$ ]]; then
  echo "Invalid BIDI_DEPTH, BIDI_REPEAT, BIDI_WIDTH, BIDI_FFN or BIDI_VARIABLE." >&2
  exit 2
fi
if [[ $variable == 1 && ($depth != 2 || $repeat != 2) ]]; then
  echo "Variable training requires BIDI_DEPTH=2 and BIDI_REPEAT=2." >&2
  exit 2
fi
shape_flags="-DBIDI_DEPTH=$depth -DBIDI_REPEAT=$repeat -DBIDI_WIDTH=$width -DBIDI_FFN=$ff -DBIDI_MIX=$mix"
if [[ $variable == 1 ]]; then shape_flags+=" -DBIDI_VARIABLE"; fi
shape_flags+=" -DBIDI_NORM=$norm"
if [[ ${BIDI_STATS:-0} == 1 ]]; then shape_flags+=" -DBIDI_STATS"; fi
if [[ ${BIDI_CRITIC:-mlp} == transformer ]]; then
  value_width=${BIDI_VALUE_WIDTH:-64}
  value_depth=${BIDI_VALUE_DEPTH:-1}
  [[ $value_width =~ ^(64|128)$ && $value_depth =~ ^[1-8]$ ]] || exit 2
  shape_flags+=" -DBIDI_VALUE -DBIDI_VALUE_WIDTH=$value_width -DBIDI_VALUE_DEPTH=$value_depth"
  split_clip=1
elif [[ ${BIDI_CRITIC:-mlp} == mlp ]]; then
  split_clip=${BIDI_SPLIT_CLIP:-0}
else
  exit 2
fi
if [[ $split_clip == 1 ]]; then
  if [[ $depth,$repeat,$width,$ff,$norm != 1,1,64,64,1 || ${BIDI:-fused} != fused ]]; then
    echo "Independent clipping currently requires a 1-layer Pre-RMSNorm 64/64 actor." >&2
    exit 2
  fi
  shape_flags+=" -DBIDI_SPLIT_CLIP"
elif [[ $split_clip != 0 ]]; then exit 2; fi
