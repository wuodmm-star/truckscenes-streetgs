#!/bin/bash
# Rolling-shutter test, SplatAD on scene 4 window 32-112 (local). Baseline = local_w32_actorcap5000 (official SplatAD +
# per-actor seed cap 5000, 8001 steps, rolling_shutter_time 0). Each run changes ONLY the dataparser rolling_shutter_time.
# Order: RS 30 ms, RS 15 ms, RS 0 repeat (= run-to-run noise). Starts after the StreetGS step-2 queue has finished.
# 19-point pre-flight (check_rs_run.py) on the config ns-train writes at start; any FAIL kills the run and the queue.
S=~/gs/out/splatad; L=$S/logs; P=$L/progress.txt; BASE=$S/local_w32_actorcap5000/splatad/run/config.yml
OUT=~/gs/out/compare_rs.txt
echo "$(date '+%F %T') queue_rs waiting for queue_step2_report.sh" >> $P
while pgrep -f '[q]ueue_step2_report.sh' >/dev/null; do sleep 60; done
echo "$(date +%T) queue_rs start" >> $P
for spec in rs30:0.030 rs15:0.015 rs0rep:0.0; do
  tag=${spec%%:*}; rs=${spec#*:}; N=w32_${tag}_8k
  DP_ARGS="--rolling-shutter-time $rs" NAME=$N bash ~/gs/run_splatad.sh --max-num-iterations 8001 \
    --pipeline.model.max-num-seed-points-per-actor 5000 &
  RP=$!
  for i in $(seq 1 120); do [ -f $S/$N/splatad/run/config.yml ] && break; sleep 5; done
  sleep 5
  ( source ~/gs/neurad-studio/.venv/bin/activate
    python ~/gs/splatad_tsc/check_rs_run.py $S/$N/splatad/run/config.yml $BASE $rs ~/gs/neurad-studio ~/gs/data/splatad_tsc/004_w32 ) \
    > $L/check_$N.txt 2>&1
  if [ $? -ne 0 ]; then
    echo "$(date +%T) $N CHECK FAIL -> run killed, queue stopped (see logs/check_$N.txt)" >> $P
    pkill -f "experiment-name $N"; wait $RP; exit 1
  fi
  echo "$(date +%T) $N check $(tail -1 $L/check_$N.txt)" >> $P
  wait $RP || { echo "$(date +%T) $N train FAILED, queue stopped" >> $P; exit 1; }
  ( source ~/gs/neurad-studio/.venv/activate-neurad; export GIT_CONFIG_GLOBAL=/dev/null; cd ~/gs/neurad-studio
    python ~/gs/splatad_tsc/render_splatad.py $S/$N/splatad/run/config.yml $S/$N/renders_test ) > $L/render_$N.log 2>&1
  echo "$(date +%T) $N render rc=$?" >> $P
  ( source ~/miniforge3/etc/profile.d/conda.sh; conda activate drivestudio; export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=$HOME/gs/drivestudio
    cd ~/gs/drivestudio; W=~/gs/out/drivestudio/truckscenes/streetgs_2cams_s4_w32_5k_base
    python tools/per_instance_from_renders.py --cfg $W/config.yaml --renders $S/$N/renders_test --out $S/$N/per_instance_test.csv --split test ) > $L/pinst_$N.log 2>&1
  echo "$(date +%T) $N pinst rc=$?" >> $P
done
# ---- report
D=~/gs/out/drivestudio/truckscenes
declare -A R=( [SA_rs0]=$S/local_w32_actorcap5000 [SA_rs0rep]=$S/w32_rs0rep_8k [SA_rs15]=$S/w32_rs15_8k [SA_rs30]=$S/w32_rs30_8k
               [SG5k]=$D/streetgs_2cams_s4_w32_5k_base )
ORDER="SA_rs0 SA_rs0rep SA_rs15 SA_rs30 SG5k"
source ~/miniforge3/etc/profile.d/conda.sh; conda activate drivestudio
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=$HOME/gs/drivestudio; cd ~/gs/drivestudio
{
echo "== $(date '+%F %T') rolling-shutter test: SplatAD 8k, scene 4 window 32-112, 2 front cams, 20 test images, same scorer + GT"
echo "only change vs SA_rs0: dataparser rolling_shutter_time (s); time_to_center_pixel 0; SA_rs0rep = SA_rs0 rerun (noise)"
echo "-- run log"; tail -14 $P
Pc=""; F=""
for n in $ORDER; do
  W=${R[$n]}; [ -s $W/per_instance_test.csv ] && Pc="$Pc $n=$W/per_instance_test.csv" || echo "MISSING per_instance_test.csv $n"
  RD=$W/renders_test; [ -d $RD ] || RD=$W/renders_png; [ -d $RD ] && F="$F $n=$RD" || echo "MISSING renders $n"
done
echo; echo "-- per-object pooled PSNR (paired object-images; rel = speed relative to the ego truck, m/s), baseline SA_rs0"
python ~/gs/compare_pinst.py $Pc
echo; echo "-- full-image PSNR (PNG renders vs drivestudio test GT)"
python ~/gs/splatad_tsc/fullimg_psnr.py $D/streetgs_2cams_s4_w32_5k_base/config.yaml $F 2>/dev/null | grep PSNR
echo; echo "-- learned image-time offsets (time_to_center_pixel adjustment, s) and SplatAD train PSNR"
source ~/gs/neurad-studio/.venv/bin/activate
for n in SA_rs0 SA_rs0rep SA_rs15 SA_rs30; do
  echo "$n:"; python ~/gs/splatad_tsc/tb_series.py ${R[$n]}/splatad/run 2>/dev/null | grep -E "ttc_pixel|Metrics Dict/psnr" | sed 's/^/  /' | cut -c1-200
done
echo "== done $(date +%T)"
} > $OUT 2>&1
echo "$(date +%T) queue_rs done -> $OUT" >> $P
