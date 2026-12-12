#!/bin/bash
# Headless Taxim demo: optical + marker-motion simulation, compared with the bundled references.
set -u
ROOT=/opt/taxim
OBJECTS=${DEMO_OBJECTS:-"square cylinder6"}
DEPTH=${DEMO_DEPTH:-1.0}
# Marker-motion loads (mm). Defaults reproduce the bundled references:
# square was made with the script defaults (0,0,1), cylinder6 with the README loads (0.3,0.4,0.5).
loads_for() {
  case $1 in
    cylinder6) d="0.3 0.4 0.5" ;;
    *)         d="0.0 0.0 1.0" ;;
  esac
  set -- $d
  DX=${DEMO_DX:-$1}; DY=${DEMO_DY:-$2}; DZ=${DEMO_DZ:-$3}
}
rc=0
rm -f $ROOT/results/* || { echo "[demo] cannot clear results/"; exit 1; }
for obj in $OBJECTS; do
  echo "[demo] optical simulation: obj=$obj depth=${DEPTH}mm (with shadow)"
  t0=$(date +%s)
  (cd $ROOT/OpticalSimulation && python simOptical.py -obj $obj -depth $DEPTH) || rc=1
  echo "[demo]   done in $(( $(date +%s) - t0 )) s"
  loads_for $obj
  echo "[demo] marker motion field: obj=$obj dx=$DX dy=$DY dz=$DZ"
  t0=$(date +%s)
  (cd $ROOT/MarkerMotionSimulation && python simMarkMotionField.py -obj $obj -dx $DX -dy $DY -dz $DZ) || rc=1
  echo "[demo]   done in $(( $(date +%s) - t0 )) s"
done
ls -l $ROOT/results
python $ROOT/docker/compare_results.py $ROOT/results $ROOT/reference_results $OBJECTS || rc=1
if [ -d /out ]; then cp $ROOT/results/* /out/ && echo "[demo] outputs copied to /out"; fi
if [ $rc -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit $rc
