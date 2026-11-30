#!/bin/bash
# SplatAD (neurad-studio, official method config "splatad") on the TruckScenes scene-4 window export.
# usage: NAME=<run> run_splatad.sh <extra ns-train method args...>   (dataparser args go after "--" via DP_ARGS env)
source ~/gs/neurad-studio/.venv/activate-neurad
export GIT_CONFIG_GLOBAL=/dev/null
O=~/gs/out/splatad; L=$O/logs; mkdir -p $L; P=$L/progress.txt
[ -e $O/$NAME ] && { echo "$(date +%T) $NAME exists, refusing" | tee -a $P; exit 3; }
echo "$(date +%T) $NAME start: $* | dp: $DP_ARGS" >> $P
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 10 > $L/gpu_$NAME.log 2>&1 & GP=$!
cd ~/gs/neurad-studio
ns-train splatad --vis tensorboard --output-dir $O --experiment-name $NAME --timestamp run "$@" \
  truckscenes-data --data $HOME/gs/data/splatad_tsc/004_w32 $DP_ARGS > $L/train_$NAME.log 2>&1
rc=$?; kill $GP; echo "$(date +%T) $NAME train rc=$rc" >> $P
exit $rc
