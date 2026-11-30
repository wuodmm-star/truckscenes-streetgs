#!/bin/bash
# After the official StreetGS 30k window run (queue_after_splatad.sh): dump PNG test renders of StreetGS official 30k and
# base 15k -> paired per-object comparison + full-image PSNR of every run against the same GT -> ~/gs/out/compare_final.txt
D=~/gs/out/drivestudio/truckscenes; S=~/gs/out/splatad; OUT=~/gs/out/compare_final.txt; LOG=~/gs/out/compare_final.log
R=$D/streetgs_2cams_s4_w32_30k_official
echo "$(date +%T) waiting for queue_after_splatad.sh" > $LOG
while pgrep -f '[q]ueue_after_splatad.sh' >/dev/null; do sleep 60; done
source ~/miniforge3/etc/profile.d/conda.sh; conda activate drivestudio
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=$HOME/gs/drivestudio
cd ~/gs/drivestudio
declare -A CSV=( [SG5k]=$D/streetgs_2cams_s4_w32_5k_base [SG15k]=$D/streetgs_2cams_s4_w32_15k_base [SG30k_off]=$R
                 [SA8k]=$S/local_w32_actorcap5000 [SA30k]=$S/local_w32_actorcap5000_30k )
ORDER="SG5k SG15k SG30k_off SA8k SA30k"
{
echo "== $(date '+%F %T') final comparison: scene 4 window frames 32-112, 2 front cams, 20 test images, same scorer + GT"
echo "SG = StreetGS (drivestudio), SA = SplatAD (neurad-studio, official except per-actor seed cap 5000)"
echo "-- run log"; tail -4 $D/interp_check/progress_win.txt; tail -4 $S/logs/progress.txt
for n in SG30k_off SG15k; do
  W=${CSV[$n]}
  if [ ! -d $W/renders_png ] && [ -f $W/checkpoint_final.pth ]; then
    python ~/gs/splatad_tsc/dump_ds_renders.py $W/checkpoint_final.pth $W/renders_png >> $LOG 2>&1; echo "dump $n rc=$?"
  fi
done
P=""; F=""
for n in $ORDER; do
  W=${CSV[$n]}
  [ -s $W/per_instance_test.csv ] && P="$P $n=$W/per_instance_test.csv" || echo "MISSING per_instance_test.csv for $n"
  RD=$W/renders_png; [ -d $W/renders_test ] && RD=$W/renders_test
  [ -d $RD ] && F="$F $n=$RD" || echo "MISSING renders for $n"
done
echo; echo "-- per-object pooled PSNR (paired object-images; rel = speed relative to the ego truck, m/s)"
python ~/gs/compare_pinst.py $P
echo; echo "-- full-image PSNR (PNG renders vs drivestudio test GT)"
python ~/gs/splatad_tsc/fullimg_psnr.py $D/streetgs_2cams_s4_w32_5k_base/config.yaml $F 2>>$LOG | grep PSNR
echo; echo "-- StreetGS official 30k per-instance summary (scored from the checkpoint)"
grep -E 'object-images|m/s:' $D/interp_check/pinst_streetgs_2cams_s4_w32_30k_official_test.log
echo; echo "-- drivestudio own test metrics (float renders; 5k base 27.405 == our PNG full-image 27.40)"
for n in SG5k SG15k SG30k_off; do echo "$n: $(cat ${CSV[$n]}/metrics/images_test_*.json 2>/dev/null | head -c 330)"; done
echo "== done $(date +%T)"
} > $OUT 2>&1
echo "$(date +%T) done" >> $LOG
