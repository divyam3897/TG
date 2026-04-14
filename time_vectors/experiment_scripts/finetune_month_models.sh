#!/bin/bash
#SBATCH --job-name=ft
#SBATCH --cpus-per-task=20
#SBATCH --time=3-00:00:00
#SBATCH --mem=100G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/avg_jobid_%j.out
#SBATCH --error=logs/avg_jobid_%j.err
#SBATCH --array=27,35

SCRIPT_DIR="${PWD}"
SEED="${SLURM_ARRAY_TASK_ID:-42}"
news_sum_train_dir="${SCRIPT_DIR}/datasets/newsroom/summarization/train/indivs/"
LR=0.0008
MODEL="t5-small"
OUT_DIR="./models_month_summarization_nolora_${MODEL}_seed_${SEED}/"

if [[ $MODEL == "t5-3b" ]]; then
    LR=0.0002
    LORA_PHRASE="--lora"
elif [[ $MODEL == "t5-large" ]]; then
    LR=0.0008
    LORA_PHRASE="--lora"
else
    LR=0.0008
    LORA_PHRASE=""
fi

if [[ -n "$news_sum_train_dir" ]]; then
    for train_year in {2012..2016}; do
        for train_month in {01..12}; do
            train_file="${news_sum_train_dir}${train_year}_${train_month}.jsonl"
            echo "Training on newsroom summarization ${train_year}_${train_month} with ${train_file}!"
            train_month_int=$((10#$train_month))
            if [[ $train_month_int -eq 01 ]]; then
                prev_month=12
                prev_year=$((train_year - 1))
            else
                prev_month=$((train_month_int - 1))
                prev_year=$train_year
            fi

            prev_month=$(printf "%02d" $prev_month)

            if [[ $train_year -eq 2012 && $train_month_int -eq 01 ]]; then
                model_name=$MODEL
            else
                model_name="${OUT_DIR}news_sum_${prev_year}_${prev_month}"
            fi
            
            echo "Using model: $model_name with learning rate: $LR"
            echo $LORA_PHRASE

            if [[ -f "$train_file" ]]; then
                output_dir="${OUT_DIR}news_sum_${train_year}_${train_month}"
                if [[ -d "$output_dir" && -f "$output_dir/config.json" ]]; then
                    echo "Skipping ${train_year}_${train_month} - model already exists at $output_dir"
                else
                    python -u ../finetuning_scripts/finetune_t5_summarization.py \
                        --model_name_or_path "$model_name" \
                        --do_train \
                        --train_file $train_file \
                        --text_column "text" \
                        --summary_column "summary" \
                        --output_dir "$output_dir" \
                        --seed $SEED \
                        --save_steps 200 \
                        --save_strategy no \
                        --learning_rate $LR \
                        --source_prefix 'summarize: ' \
                        --gradient_accumulation_steps 8 \
                        --ddp_find_unused_parameters False \
                        --per_device_train_batch_size 2 \
                        --per_device_eval_batch_size 2 \
                        --predict_with_generate \
                        $LORA_PHRASE
                fi
            else
                echo "Skipping ${train_year}_${train_month} as no file was found."
            fi
        done
    done
fi