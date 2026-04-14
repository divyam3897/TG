#!/bin/bash
set -e
# cd "$(dirname "$0")/.."
# export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

DATASET=yearbook
SPLIT_TIME=1970
EVAL_NEXT=10
LOG_DIR=./checkpoints/yearbook
RESULTS_DIR=./stream_results
SEEDS=(1 4 6 7 9)
STRATEGIES=(latest average taylor downscaling)

COMMON="--dataset=${DATASET} --eval_next_timesteps=${EVAL_NEXT} --split_time=${SPLIT_TIME} --log_dir=${LOG_DIR} --results_dir=${RESULTS_DIR}"

METHODS=(erm groupdro irm coral agem ewc ft)
declare -A METHOD_ARGS
METHOD_ARGS[erm]="--method=erm --mini_batch_size=32 --train_update_iter=300 --lr=0.001"
METHOD_ARGS[groupdro]="--method=groupdro --num_groups=10 --group_size=5 --mini_batch_size=32 --train_update_iter=300 --lr=0.001"
METHOD_ARGS[irm]="--method=irm --irm_lambda=1.0 --irm_penalty_anneal_iters=0 --num_groups=10 --group_size=5 --mini_batch_size=32 --train_update_iter=300 --lr=0.001"
METHOD_ARGS[coral]="--method=coral --coral_lambda=0.9 --momentum=0.99 --num_groups=10 --group_size=5 --mini_batch_size=32 --train_update_iter=300 --lr=0.001"
METHOD_ARGS[agem]="--method=agem --buffer_size=1000 --mini_batch_size=32 --train_update_iter=300 --lr=0.001"
METHOD_ARGS[ewc]="--method=ewc --ewc_lambda=0.5 --online --mini_batch_size=32 --train_update_iter=300 --lr=0.001"
METHOD_ARGS[ft]="--method=ft --mini_batch_size=32 --train_update_iter=300 --lr=0.001"

for seed in "${SEEDS[@]}"; do
  for method in "${METHODS[@]}"; do
    echo "=== Training ${method} seed=${seed} ==="
    python main.py ${COMMON} ${METHOD_ARGS[$method]} --random_seed=${seed} --eval_strategy=latest

    if [ "${method}" = "ft" ]; then
      for strategy in "${STRATEGIES[@]}"; do
        if [ "${strategy}" = "latest" ]; then
          continue
        fi
        echo "=== Evaluating FT seed=${seed} strategy=${strategy} ==="
        python main.py ${COMMON} ${METHOD_ARGS[ft]} --random_seed=${seed} --eval_only --eval_strategy=${strategy}
      done
    fi
  done
done

echo "=== All yearbook experiments complete ==="
