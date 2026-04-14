import os
import time
import torch
import numpy as np
import csv
import argparse

from datetime import datetime
from datasets import load_dataset
from dateutil.relativedelta import relativedelta
import evaluate
import nltk

from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    AutoModelForSeq2SeqLM,
    set_seed,
)

from eval_utils import (
    get_repo_root,
    get_script_dir,
    get_training_args,
    compute_euclidean_distance,
    build_predicted_model,
)
from peft import PeftModel

class DataArgs:
    def __init__(self):
        self.validation_file = None
        self.ignore_pad_token_for_loss = True
        self.pad_to_max_length = False
        self.max_source_length = 1024
        self.max_target_length = 128
        self.val_max_target_length = None
        self.num_beams = None
        self.preprocessing_num_workers = None
        self.overwrite_cache = False
        self.source_prefix = 'summarize: '
        self.text_column = "text"
        self.summary_column = "summary"
        
        self.max_eval_samples = None  
        self.lora = True


def evaluate_with_trainer(
    model,
    tokenizer,
    eval_dataset,
    data_args: DataArgs,
    training_args: Seq2SeqTrainingArguments,
    metric_key_prefix="eval"
):
    label_pad_token_id = -100 if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=label_pad_token_id,
        pad_to_multiple_of=8 if training_args.fp16 else None,
    )

    metric = evaluate.load("rouge")

    def postprocess_text(preds, labels):
        preds = [pred.strip() for pred in preds]
        labels = [label.strip() for label in labels]
        # For ROUGE, separate sentences by newline
        preds = ["\n".join(nltk.sent_tokenize(pred)) for pred in preds]
        labels = ["\n".join(nltk.sent_tokenize(label)) for label in labels]
        return preds, labels

    def compute_metrics(eval_preds):
        preds, label_ids = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        if data_args.ignore_pad_token_for_loss:
            label_ids = np.where(label_ids != -100, label_ids, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)
        result = metric.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
    
        result = {k: v * 100 for k, v in result.items()}
        prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds]
        result["gen_len"] = np.mean(prediction_lens)
        return result

    if data_args.lora and isinstance(model, PeftModel):
        model = model.merge_and_unload()
        
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=None,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics if training_args.predict_with_generate else None,
    )

    metrics = None
    for attempt in range(5):
        try:
            metrics = trainer.evaluate(
                max_length=(
                    training_args.generation_max_length
                    if training_args.generation_max_length is not None
                    else data_args.val_max_target_length
                ),
                num_beams=(
                    data_args.num_beams
                    if data_args.num_beams is not None
                    else training_args.generation_num_beams
                ),
                metric_key_prefix=metric_key_prefix
            )
            break
        except Exception as e:
            print(f"Exception in evaluate: {e}; sleeping 60s.")
            time.sleep(60)
    
    max_eval_samples = data_args.max_eval_samples if data_args.max_eval_samples is not None else len(eval_dataset)
    metrics["eval_samples"] = min(max_eval_samples, len(eval_dataset))
        
    if metrics is None:
        metrics = {}
    return metrics


def preprocess_function(examples):
    inputs, targets = [], []
    text_column = data_args.text_column
    summary_column = data_args.summary_column
    for i in range(len(examples[text_column])):
        if examples[text_column][i] and examples[summary_column][i]:
            inputs.append(examples[text_column][i])
            targets.append(examples[summary_column][i])
    padding = "max_length" if data_args.pad_to_max_length else False
    prefix = data_args.source_prefix if data_args.source_prefix is not None else ""
    
    inputs = [prefix + inp for inp in inputs]
    model_inputs = tokenizer(
        inputs, 
        max_length=data_args.max_source_length, 
        padding=padding,
        truncation=True
    )
    
    labels = tokenizer(
            targets, 
            max_length=data_args.max_target_length, 
            padding=padding,
            truncation=True
        )
    if padding == "max_length" and data_args.ignore_pad_token_for_loss:
            labels["input_ids"] = [
                [(l if l != tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]
            ]
    model_inputs["labels"] = labels["input_ids"]
    
    return model_inputs


def main():
    parser = argparse.ArgumentParser(description="Run evaluation with a specific seed.")
    parser.add_argument("--seed", type=int, default=67, help="Random seed for reproducibility.")
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["recent", "average", "downscale", "taylor", "oracle"],
        required=True,
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="t5-large",
        choices=["t5-small", "t5-large"],
        help="Model size (used for default downscale factor).",
    )
    parser.add_argument(
        "--downscale-factor",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--model-directory",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
    )
    args = parser.parse_args()

    seed = args.seed
    strategy = args.strategy
    model_name = args.model_name
    downscale_factor = (
        args.downscale_factor
        if args.downscale_factor is not None
        else (0.956892 if model_name == "t5-small" else 0.988181)
    )

    repo_root = get_repo_root()
    script_dir = get_script_dir()
    news_sum_eval_dir = os.path.join(repo_root, "datasets", "newsroom", "summarization", "test")
    results_dir = (
        args.results_dir
        if args.results_dir is not None
        else os.path.join(script_dir, "alpha_results")
    )
    os.makedirs(results_dir, exist_ok=True)

    start_date = datetime(2012, 1, 1)
    end_date = datetime(2017, 1, 1)
    date_list = []
    current = start_date
    while current <= end_date:
        date_list.append((current.year, current.month))
        current += relativedelta(months=1)
    setting = "current_model"
    model_directory = (
        args.model_directory
        if args.model_directory is not None
        else os.path.join(script_dir, f"models_month_summarization_{model_name}_seed_{seed}")
    )
    avg_model_directory = os.path.join(script_dir, "models_avg_pre", f"models_all_{model_name}_seed_{seed}")

    T = len(date_list)

    global data_args
    data_args = DataArgs()
    training_args = get_training_args()
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    eval_datasets = [None] * T
    time_steps = []
    for i, (eval_year, eval_month) in enumerate(date_list):
        ts_str = f"news_sum_{eval_year}_{eval_month:02d}"
        time_steps.append(ts_str)

        val_file = os.path.join(news_sum_eval_dir, f"{eval_year}_{eval_month:02d}.jsonl")
        
        if not os.path.exists(val_file):
            print(f"[WARN] No eval file {val_file} for time step {ts_str}. Skipping.")
            continue

        print(f"Loading eval file: {val_file}")
        raw_datasets = load_dataset("json", data_files={"validation": val_file})

        if "validation" not in raw_datasets:
            raise ValueError("--do_eval requires a validation dataset")
        
        eval_dataset = raw_datasets["validation"]
        print(f"Loaded {len(eval_dataset)} examples from {val_file}")
        if data_args.max_eval_samples is not None:
            max_eval_samples = min(len(eval_dataset), data_args.max_eval_samples)
            eval_dataset = eval_dataset.select(range(max_eval_samples))
        
        column_names = eval_dataset.column_names
        with training_args.main_process_first(desc=f"validation dataset map pre-processing {ts_str}"):
            eval_dataset = eval_dataset.map(
                preprocess_function,
                batched=True,
                num_proc=data_args.preprocessing_num_workers,
                remove_columns=column_names,
                load_from_cache_file=not data_args.overwrite_cache,
                desc=f"Running tokenizer on validation dataset for {ts_str}",
            )

        eval_datasets[i] = eval_dataset

    model_dirs = [os.path.join(model_directory, ts) for ts in time_steps]

    total_count_time = 13
    for time_idx in range(total_count_time):
      best_for_t = {}
      for t in range(2, T - (time_idx + 1)):
        eval_dataset_t = eval_datasets[t + time_idx]
        if eval_dataset_t is None:
            print(f"[WARN] No eval dataset for t={t + time_idx} ({time_steps[t + time_idx]}). Skipping.")
            continue

        idx_eval = t + time_idx
        idx_tminus1 = idx_eval - 1
        idx_tminus2 = idx_eval - 2
        model_tminus1_path = model_dirs[idx_tminus1]
        model_tminus2_path = model_dirs[idx_tminus2]
        avg_path_tminus1 = os.path.join(avg_model_directory, time_steps[idx_tminus1])
        model_t_path = model_dirs[idx_eval]

        if strategy == "average" and not os.path.isdir(avg_path_tminus1):
            print(f"[WARN] Avg path not found: {avg_path_tminus1}. Skipping.")
            continue
        if strategy == "oracle" and not os.path.isdir(model_t_path):
            print(f"[WARN] Oracle model path not found: {model_t_path}. Skipping.")
            continue

        print(f"\n===== Time step t={idx_eval}: strategy={strategy}, evaluate on {time_steps[idx_eval]} =====")
        taylor_alpha = idx_eval - idx_tminus1
        model = build_predicted_model(
            strategy=strategy,
            model_tminus1_path=model_tminus1_path,
            model_tminus2_path=model_tminus2_path,
            avg_path=avg_path_tminus1,
            downscale_factor=downscale_factor,
            taylor_alpha=taylor_alpha,
            device=device,
            lora=data_args.lora,
            model_t_path=model_t_path,
        )
        if model.config.decoder_start_token_id is None:
            raise ValueError("Make sure that `config.decoder_start_token_id` is correctly defined")

        metrics = evaluate_with_trainer(
            model=model,
            tokenizer=tokenizer,
            eval_dataset=eval_dataset_t,
            data_args=data_args,
            training_args=training_args,
            metric_key_prefix="eval",
        )
        loss = metrics.get("eval_loss", 0.0)
        print(f"  => eval_loss={loss:.2f}")
        best_for_t[idx_eval] = {"metrics": metrics, "eval_loss": loss}
        del model
        torch.cuda.empty_cache()

      if not best_for_t:
        continue
      all_metric_keys = sorted(set().union(*(best_for_t[tt]["metrics"].keys() for tt in best_for_t)))
      for tt in sorted(best_for_t.keys()):
        info = best_for_t[tt]
        print(f" Time t={tt} ({time_steps[tt]}): loss={info['eval_loss']:.2f}")
      csv_path = os.path.join(
          results_dir,
          f"{setting}_{strategy}_loss_{model_name}_idx_{time_idx}_{seed}.csv",
      )
      with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Time_Index", "Time_Step"] + all_metric_keys)
        for tt in sorted(best_for_t.keys()):
          info = best_for_t[tt]
          writer.writerow([tt, time_steps[tt]] + [info["metrics"].get(k, "N/A") for k in all_metric_keys])
      print(f"Done. Metrics saved to {csv_path}.")

if __name__ == "__main__":
    main()
