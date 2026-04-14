import argparse
import gc
import os
from datetime import datetime
from dateutil.relativedelta import relativedelta

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftConfig, PeftModel

from eval_utils import get_script_dir


def get_date_list_and_time_steps(task: str):
    start_date = datetime(2012, 1, 1)
    end_date = datetime(2016, 12, 1)
    date_list = []
    current = start_date
    while current <= end_date:
        date_list.append((current.year, current.month))
        current += relativedelta(months=1)
    time_steps = [f"news_sum_{y:04d}_{m:02d}" for y, m in date_list]
    return date_list, time_steps


def main():
    parser = argparse.ArgumentParser(description="Average monthly model parameters.")
    parser.add_argument(
        "--task",
        type=str,
        choices=["summarization"],
        help="Task: summarization (news_sum_*).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="t5-small",
        choices=["t5-small", "t5-large"],
        help="Model size.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[27, 35, 42, 52, 67],
        help="Seeds to process.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    script_dir = get_script_dir()
    date_list, time_steps = get_date_list_and_time_steps(args.task)
    print(f"Time steps ({len(time_steps)}): {time_steps[:5]} ...")

    model_dir_tpl = os.path.join(script_dir, "models_month_summarization_{model}_seed_{seed}")
    output_dir_tpl = os.path.join(script_dir, "models_avg_pre", "models_all_{model}_seed_{seed}")

    def is_peft_checkpoint(path):
        """True if path contains PEFT/LoRA adapter (adapter_config.json), not a full model (config.json)."""
        return os.path.isfile(os.path.join(path, "adapter_config.json"))

    def load_model(path):
        if is_peft_checkpoint(path):
            config = PeftConfig.from_pretrained(path)
            model = AutoModelForSeq2SeqLM.from_pretrained(config.base_model_name_or_path)
            model = PeftModel.from_pretrained(model, path, config=config)
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device).eval()
        return model

    def checkpoint_valid(path):
        return os.path.isdir(path) and (
            os.path.isfile(os.path.join(path, "config.json"))
            or os.path.isfile(os.path.join(path, "adapter_config.json"))
        )

    for seed in args.seeds:
        print(f"Processing {args.task} model {args.model_name} seed {seed}")
        model_directory = model_dir_tpl.format(model=args.model_name, seed=seed)
        output_directory = output_dir_tpl.format(model=args.model_name, seed=seed)
        model_dirs = [os.path.join(model_directory, ts) for ts in time_steps]
        first_ckpt = model_dirs[0]
        if not checkpoint_valid(first_ckpt):
            print(f" First checkpoint missing or invalid (need config.json or adapter_config.json): {first_ckpt}")
            continue

        os.makedirs(output_directory, exist_ok=True)
        theta_avg = load_model(model_dirs[0])
        theta_avg.eval()
        count = 0

        for t, model_dir in enumerate(model_dirs[1:], start=1):
            print(f"  Processing {time_steps[t]} ({args.model_name} seed {seed})")
            if not checkpoint_valid(model_dir):
                print(f"Checkpoint missing or invalid: {model_dir}. Stopping this seed (average would be wrong).")
                break
            current_model = load_model(model_dir)
            for param_avg, param_current in zip(theta_avg.parameters(), current_model.parameters()):
                param_avg.data.mul_(count).add_(param_current.data).div_(count + 1)
            count += 1
            tokenizer = AutoTokenizer.from_pretrained(model_dir)
            save_path = os.path.join(output_directory, time_steps[t])
            theta_avg.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            print(f"  Saved theta_avg for {time_steps[t]} to {save_path}")
            del current_model
            torch.cuda.empty_cache()
            gc.collect()

if __name__ == "__main__":
    main()
