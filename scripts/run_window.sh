#!/bin/bash
# Window screening run: scene 4, frames 32-112 (81 frames, ~half of the oncoming-vehicle test evidence), 2 front cams,
# no out-of-box cull (our base), + per-instance eval (test, train). Compare window runs only with window runs.
# usage: TAG=_x SCHED=15k|8k|5k|smoke run_win.sh <overrides...>   -> run streetgs_2cams_s4_w32_<SCHED><TAG>
# SCHED=official: official StreetGS (configs/streetgs.yaml defaults: 30k steps, out-of-box cull ON) on the same window
source ${CONDA_SH:-~/miniforge3/etc/profile.d/conda.sh}; conda activate drivestudio
DS=${DS:-~/gs/drivestudio}; [ -d /usr/lib/wsl/lib ] && export LD_LIBRARY_PATH=/usr/lib/wsl/lib; export PYTHONPATH=$DS
OUT_ROOT=${OUT_ROOT:-~/gs/out/drivestudio}; O=$OUT_ROOT/truckscenes; mkdir -p $O/interp_check; L=$O/interp_check; R=streetgs_2cams_s4_w32_${SCHED}${TAG}; P=$L/progress_win.txt
G=trainer.gaussian_ctrl_general_cfg; RG=model.RigidNodes.ctrl
case $SCHED in
  official) SC="";;
  15k)   SC="trainer.optim.num_iters=15000 $G.stop_split_at=7500 $G.stop_screen_size_at=2000 $RG.stop_split_at=10000 $RG.stop_screen_size_at=15000";;
  8k)    SC="trainer.optim.num_iters=8000 $G.stop_split_at=4000 $G.stop_screen_size_at=1000 $RG.stop_split_at=5000 $RG.stop_screen_size_at=8000";;
  5k)    SC="trainer.optim.num_iters=5000 $G.stop_split_at=2500 $G.stop_screen_size_at=600 $RG.stop_split_at=3100 $RG.stop_screen_size_at=5000";;
  smoke) SC="trainer.optim.num_iters=1500 $G.stop_split_at=1400 $G.stop_screen_size_at=600 $RG.stop_split_at=1400 $RG.stop_screen_size_at=1500 $RG.reset_alpha_interval=600";;
  *) echo "SCHED?"; exit 2;;
esac
WIN="data.start_timestep=32 data.end_timestep=112 $RG.cull_out_of_bound=False"
[ "$SCHED" = official ] && WIN="data.start_timestep=32 data.end_timestep=112"
[ -e $O/$R ] && { echo "$(date +%T) $R exists, refusing to overwrite" | tee -a $P; exit 3; }
cd $DS
echo "$(date +%T) win $R start: $*" >> $P
python tools/train.py --config_file configs/streetgs.yaml --output_root $OUT_ROOT --project truckscenes \
  --run_name $R dataset=truckscenes/2cams data.data_root=data/truckscenes/processed_10Hz/mini data.scene_idx=4 \
  data.pixel_source.test_image_stride=8 render.render_full=False render.render_novel=null $SC $WIN "$@" > $L/train_$R.log 2>&1
rc=$?; echo "$(date +%T) win $R train rc=$rc" >> $P
[ "$SCHED" = smoke ] && exit $rc
for sp in test train; do
  python tools/per_instance_metrics.py --ckpt $O/$R/checkpoint_final.pth --out $O/$R/per_instance_$sp.csv --split $sp > $L/pinst_${R}_$sp.log 2>&1
  rc=$?; echo "$(date +%T) win $R pinst $sp rc=$rc" >> $P
done
