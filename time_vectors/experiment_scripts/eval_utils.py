import os
import torch
from transformers import Seq2SeqTrainingArguments, AutoModelForSeq2SeqLM
from peft import PeftConfig, PeftModel


def get_script_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def get_training_args():
    return Seq2SeqTrainingArguments(
        output_dir="./test_outputs",
        do_train=False,
        do_eval=True,
        predict_with_generate=True,
        per_device_eval_batch_size=2,
        generation_max_length=128,
        logging_strategy="no",
    )


def compute_euclidean_distance(model1, model2):
    vec1 = torch.cat([p.detach().cpu().flatten() for p in model1.parameters()])
    vec2 = torch.cat([p.detach().cpu().flatten() for p in model2.parameters()])
    return torch.norm(vec1 - vec2).item()


def build_predicted_model(
    strategy: str,
    model_tminus1_path: str,
    model_tminus2_path: str,
    avg_path: str,
    model_t_path: str,
    downscale_factor: float,
    taylor_alpha: float,
    device: torch.device,
    lora: bool,
):
    def _is_peft_path(path):
        return os.path.isfile(os.path.join(path, "adapter_config.json"))

    def load_model(path):
        if _is_peft_path(path):
            config = PeftConfig.from_pretrained(path, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(config.base_model_name_or_path)
            model = PeftModel.from_pretrained(model, path, config=config, local_files_only=True)
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True).to(device)
        model.eval()
        return model

    if strategy == "oracle":
        return load_model(model_t_path)
    if strategy == "recent":
        return load_model(model_tminus1_path)
    if strategy == "average":
        return load_model(avg_path)

    model_tminus1 = load_model(model_tminus1_path)
    state_tminus1 = model_tminus1.state_dict()

    if strategy == "downscale":
        for name in state_tminus1:
            state_tminus1[name] = state_tminus1[name].mul(downscale_factor)
        model_tminus1.load_state_dict(state_tminus1)
        return model_tminus1

    if strategy == "taylor":
        model_tminus2 = load_model(model_tminus2_path)
        state_tminus2 = model_tminus2.state_dict()
        del model_tminus2
        if device.type == "cuda":
            torch.cuda.empty_cache()
        for name in state_tminus1:
            if name in state_tminus2 and state_tminus2[name].shape == state_tminus1[name].shape:
                state_tminus1[name] = state_tminus1[name] + float(taylor_alpha) * (state_tminus1[name] - state_tminus2[name])
        model_tminus1.load_state_dict(state_tminus1)
        return model_tminus1

    raise ValueError(f"Unknown strategy: {strategy}")
