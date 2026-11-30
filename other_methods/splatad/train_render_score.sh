#!/bin/bash
# SplatAD full 30k, official except max_num_seed_points_per_actor=5000 (fix of the seeding flaw that made the official run
# diverge) -> render the 20 test images -> per-instance score with the validated scorer
N=local_w32_actorcap5000_30k; O=~/gs/out/splatad; L=$O/logs; P=$L/progress.txt
NAME=$N bash ~/gs/run_splatad.sh --pipeline.model.max-num-seed-points-per-actor 5000
( source ~/gs/neurad-studio/.venv/activate-neurad; cd ~/gs/neurad-studio
  python ~/gs/splatad_tsc/render_splatad.py $O/$N/splatad/run/config.yml $O/$N/renders_test ) > $L/render_$N.log 2>&1
echo "$(date +%T) $N render rc=$?" >> $P
( source ~/miniforge3/etc/profile.d/conda.sh; conda activate drivestudio; export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=$HOME/gs/drivestudio
  cd ~/gs/drivestudio; W=~/gs/out/drivestudio/truckscenes/streetgs_2cams_s4_w32_5k_base
  python tools/per_instance_from_renders.py --cfg $W/config.yaml --renders $O/$N/renders_test --out $O/$N/per_instance_test.csv --split test > $L/pinst_$N.log 2>&1 )
echo "$(date +%T) $N pinst rc=$?" >> $P
