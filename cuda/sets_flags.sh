# Sourced by the CUDA trainer and the differential checker.
case "${SETS_KERNEL:-reference}" in
  reference) sets_kernel=0 ;;
  split) sets_kernel=1 ;;
  bf16) sets_kernel=2 ;;
  fast) sets_kernel=3 ;;
  *) echo "Unknown SETS_KERNEL" >&2; exit 2 ;;
esac
if [[ $sets_kernel != 0 && ${DEEP_SETS:-0} == 0 ]]; then
  echo "Select a Deep Sets model first" >&2
  exit 2
fi
if [[ $sets_kernel != 0 && $sets_kernel != 2 && ${DEEP_SETS:-0} != 2 && ${DEEP_SETS:-0} != 4 ]]; then
  echo "Split decoders require DEEP_SETS=2 or 4" >&2
  exit 2
fi
if [[ ${DEEP_SETS:-0} == 8 && $sets_kernel != 0 ]]; then
  echo "F auxiliary training requires SETS_KERNEL=reference" >&2
  exit 2
fi
