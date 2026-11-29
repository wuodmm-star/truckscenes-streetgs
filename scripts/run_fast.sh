#!/bin/bash
# FAST screening run (15k iterations, densification milestones halved) + per-instance eval (test + train).
# usage: TAG=_x [ENV=...] run_fast.sh <scene> <overrides...>   -> run streetgs_2cams_s<scene>_fast<TAG>
# Compare fast runs only with fast runs.
source ${CONDA_SH:-~/miniforge3/etc/profile.d/conda.sh}; conda activate drivestudio
DS=${DS:-~/gs/drivestudio}; [ -d /usr/lib/wsl/lib ] && export LD_LIBRARY_PATH=/usr/lib/wsl/lib; export PYTHONPATH=$DS
S=$1; shift; OUT_ROOT=${OUT_ROOT:-~/gs/out/drivestudio}; O=$OUT_ROOT/truckscenes; mkdir -p $O/interp_check; L=$O/interp_check; R=streetgs_2cams_s${S}_fast${TAG}
FAST="trainer.optim.num_iters=15000 trainer.gaussian_ctrl_general_cfg.stop_split_at=7500 \
trainer.gaussian_ctrl_general_cfg.stop_screen_size_at=2000 model.RigidNodes.ctrl.stop_split_at=10000 \
model.RigidNodes.ctrl.stop_screen_size_at=15000"
cd $DS
echo "$(date +%T) fast $R start: $*" >> $L/progress.txt
python tools/train.py --config_file configs/streetgs.yaml --output_root $OUT_ROOT --project truckscenes \
  --run_name $R dataset=truckscenes/2cams data.data_root=data/truckscenes/processed_10Hz/mini data.scene_idx=$S \
  data.pixel_source.test_image_stride=8 render.render_full=False render.render_novel=null $FAST "$@" > $L/train_$R.log 2>&1
rc=$?; echo "$(date +%T) fast $R exit $rc" >> $L/progress.txt
for sp in test train; do
  python tools/per_instance_metrics.py --ckpt $O/$R/checkpoint_final.pth --out $O/$R/per_instance_$sp.csv --split $sp > $L/pinst_${R}_$sp.log 2>&1
  rc=$?; echo "$(date +%T) fast $R pinst $sp exit $rc" >> $L/progress.txt
done
