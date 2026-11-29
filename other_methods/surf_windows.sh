#!/bin/bash
# SurfaceGS does not fit 196 frames into 24 GB -> 4 windows of 49 frames (the authors' Waymo config uses 49 frames,
# 61-109). Test frames stay drivestudio's 8,16,...,192 (absolute-frame split). Renders are renamed to absolute frame
# numbers and scored together with the same per-instance script as all other methods.
while pgrep -f "[b]z_run.sh bezier" > /dev/null; do sleep 30; done
P=/root/jobs/progress.txt; L=/root/out/logs; R=surfacegs_2cams_s4_win49; ALL=/root/bzout/$R/renders_abs
mkdir -p $ALL
source /root/miniforge3/etc/profile.d/conda.sh; conda activate surfacegs
export BZ_NCAM=2 BZ_HW=314,660 OMP_NUM_THREADS=4
for w in "0 48" "49 97" "98 146" "147 195"; do
  set -- $w; s=$1; e=$2; OUT=/root/bzout/surfacegs_s4_w$s
  echo "$(date +%T) [surfwin] window $s-$e start" >> $P
  cd /root/gs/SurfaceGS && python train.py --config configs/waymo/017.yaml source_path=/root/bzdata/004 model_path=$OUT \
    cam_num=2 camera_list=[0,1] start_time=$s end_time=$e testhold=8 undistort=False > $L/train_${R}_w$s.log 2>&1
  echo "$(date +%T) [surfwin] window $s-$e train rc=$?" >> $P
  for f in $OUT/eval/exp_record/*_rgbs.png; do
    b=$(basename $f); fr=${b%%_*}; rest=${b#*_}
    cp $f $ALL/$(printf "%03d" $((10#$fr + s)))_$rest
  done
  rm -f $OUT/*.pth $OUT/chkpnt*.pth 2>/dev/null
done
conda deactivate; conda activate drivestudio; cd /root/gs/drivestudio
REF=/workspace/results/streetgs_2cams_s4_fast_nooob_8k_cloud
for sp in test train; do
  python tools/per_instance_from_renders.py --ckpt $REF/none.pth --renders $ALL --out /root/bzout/$R/per_instance_$sp.csv --split $sp > $L/pinst_${R}_$sp.log 2>&1
  echo "$(date +%T) [surfwin] pinst $sp rc=$?" >> $P
done
mkdir -p /workspace/results/$R && cp /root/bzout/$R/per_instance_*.csv /workspace/results/$R/ 2>/dev/null
cp $L/train_${R}_w*.log /workspace/results/$R/ 2>/dev/null
echo "$(date +%T) [surfwin] $R done (csv: $(ls /root/bzout/$R/per_instance_*.csv 2>/dev/null | wc -l))" >> $P
