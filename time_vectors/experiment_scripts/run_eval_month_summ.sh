#!/bin/bash
# Summarization eval only (newsroom monthly). Run with run_eval_month_wmt.sh in parallel if desired.
# sbatch --array=0,1,2,3,4 run_eval_month_summ.sh   (one job per strategy: recent, average, downscale, taylor, oracle)
#SBATCH --job-name=eval_summ
#SBATCH --cpus-per-task=20
#SBATCH --time=1-00:00:00
#SBATCH --mem=100G
#SBATCH --partition=a100_short,radiology
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=a100-4018
#SBATCH --output=logs/eval_summ_%A_%a.out
#SBATCH --error=logs/eval_summ_%A_%a.err
#SBATCH --array=0,1,2,3,4

SCRIPT_DIR="${PWD}"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$SCRIPT_DIR" || exit 1
mkdir -p logs
export REPO_ROOT

if [[ -f "$REPO_ROOT/.venv/bin/activate" ]]; then
    source "$REPO_ROOT/.venv/bin/activate"
    echo "Activated venv at $REPO_ROOT/.venv"
else
    echo "ERROR: venv not found at $REPO_ROOT/.venv"
    exit 1
fi

case "${SLURM_ARRAY_TASK_ID}" in
  0) STRATEGY=recent ;;
  1) STRATEGY=average ;;
  2) STRATEGY=downscale ;;
  3) STRATEGY=taylor ;;
  4) STRATEGY=oracle ;;
  *) echo "Unexpected array index ${SLURM_ARRAY_TASK_ID}"; exit 1 ;;
esac

SEED="${SEED:-35}"
MODEL_NAME="${MODEL_NAME:-t5-small}"
if [[ -z "${MODEL_DIR}" ]]; then
    MODEL_DIR="${SCRIPT_DIR}/models_month_summarization_nolora_${MODEL_NAME}_seed_${SEED}"
fi
if [[ -z "${RESULTS_DIR}" ]]; then
    RESULTS_DIR="${SCRIPT_DIR}/alpha_results_summ_${MODEL_NAME}_seed_${SEED}"
fi

export HF_HOME="${SCRIPT_DIR}/.cache_hf_${STRATEGY}"
mkdir -p "${HF_HOME}"

echo "Summarization eval: strategy=$STRATEGY model=$MODEL_NAME seed=$SEED model_dir=$MODEL_DIR results_dir=$RESULTS_DIR"
python -u get_monthly_summ_parameters.py \
    --strategy "$STRATEGY" \
    --model-name "$MODEL_NAME" \
    --seed "$SEED" \
    --model-directory "$MODEL_DIR" \
    --results-dir "$RESULTS_DIR"
echo "Done. Strategy=$STRATEGY"
