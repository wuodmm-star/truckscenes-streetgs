#!/bin/bash
# train one BezierGS-family method on one converted TruckScenes scene (official per-scene Waymo config, only the
# camera / frame / split settings changed), then score its test renders with drivestudio's per-instance script.
# usage: bz_run.sh <bezier|surfacegs> <scene 3-digit> [extra key=value overrides]
M=$1; S=$2; shift 2
P=/root/jobs/progress.txt; L=/root/out/logs; mkdir -p $L /workspace/results
case $M in bezier) REPO=/root/gs/BezierGS; CFG=configs/waymo/006.yaml;; surfacegs) REPO=/root/gs/SurfaceGS; CFG=configs/waymo/017.yaml;; esac
R=${M}_2cams_s${S#0}; [ "$S" = "004" ] && R=${M}_2cams_s4
OUT=/root/bzout/$R
source /root/miniforge3/etc/profile.d/conda.sh; conda activate $M
export BZ_NCAM=2 BZ_HW=314,660 OMP_NUM_THREADS=4
echo "$(date +%T) [bzrun] $R start" >> $P
cd $REPO && python train.py --config $CFG source_path=/root/bzdata/$S model_path=$OUT \
  cam_num=2 camera_list=[0,1] start_time=0 end_time=-1 testhold=8 undistort=False "$@" > $L/train_$R.log 2>&1
rc=$?; echo "$(date +%T) [bzrun] $R train rc=$rc" >> $P
conda deactivate; conda activate drivestudio
cd /root/gs/drivestudio
REF=/workspace/results/streetgs_2cams_s4_fast_nooob_8k_cloud   # only its config.yaml (data settings) is used
for sp in test train; do
  python tools/per_instance_from_renders.py --ckpt $REF/none.pth --renders $OUT/eval/exp_record --out $OUT/per_instance_$sp.csv --split $sp > $L/pinst_${R}_$sp.log 2>&1
  echo "$(date +%T) [bzrun] $R pinst $sp rc=$?" >> $P
done
mkdir -p /workspace/results/$R
cp $OUT/per_instance_*.csv $OUT/config.yaml /workspace/results/$R/ 2>/dev/null; cp $OUT/eval/metrics_*.json /workspace/results/$R/ 2>/dev/null
cp $L/train_$R.log /workspace/results/$R/ 2>/dev/null
echo "$(date +%T) [bzrun] $R done (csv: $(ls $OUT/per_instance_*.csv 2>/dev/null | wc -l))" >> $P
