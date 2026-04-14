<div align="center">

# Temporal Generalization: A Reality Check

[![Conference](http://img.shields.io/badge/ICLR-2026-113259.svg)](https://iclr.cc/)
[![Paper](http://img.shields.io/badge/Paper-OpenReview-FF6B6B.svg)](https://openreview.net/pdf?id=Wz0ILlbh9U)

</div>

**Authors**: [Divyam Madaan](https://dmadaan.com/), [Sumit Chopra](https://www.spchopra.net/), [Kyunghyun Cho](https://kyunghyuncho.me/)

TL;DR: The key to temporal generalization is not to design new algorithms, but to identify the reasonable assumptions about how the data generating process evolves over time.


## Abstract
Machine learning (ML) models often struggle to maintain performance under distribution shifts, leading to inaccurate predictions on unseen future data. In this work, we investigate whether and under what conditions models can achieve such a generalization when relying solely on past data. We explore two primary approaches: convex combinations of past model parameters (parameter interpolation) and explicit extrapolation beyond the convex hull of past parameters (parameter extrapolation). We benchmark several methods within these categories on a diverse set of temporal tasks, including language modeling, news summarization, news tag prediction, academic paper categorization, satellite image-based land use classification over time, and historical yearbook photo gender prediction. Our empirical findings show that none of the evaluated methods consistently outperforms the simple baseline of using the latest available model parameters in all scenarios. In the absence of access to future data or robust assumptions about the underlying data-generating process, these results underscore the inherent difficulties of generalizing and extrapolating to future data and warrant caution when evaluating claims of such generalization.

<p align="center">
  <img src="images/cumulative_plot.png" width="45%" alt="Performance degrades over time" />
  <img src="images/concept_figure.png" width="50%" alt="Temporal generalization framework" />
</p>
<p align="justify">
<small>
<strong>(Left) Performance degrades over time.</strong> The widening performance gap between a stale model trained once in January 2012 (red) and a monthly updated model (green) illustrates the decay in performance over time. The evaluation was conducted using data from March 2012 onward. <strong>(Right) Temporal generalization framework.</strong> Across sequential learning stages ($S_t$ on the y-axis), a model $f_{\theta_t}$ is trained on data $\mathcal{D}_t$ (orange) initialized with $\theta_{t-1}$ from the previous stage. This generates a sequence of historical parameters. This sequence is used to estimate future parameters $\widetilde{\theta}_{t+\delta}$, which are used to evaluate future data (blue) $\mathcal{D}_{t+\delta}$ for $\delta > 0$ (x-axis).
</small>
</p>



## 🚀 Getting Started

### Prerequisites

To set up the environment and install the necessary dependencies, run the following command:

```bash
uv venv --python 3.11 && uv pip install -r requirements.txt
```

## 📚 Datasets Overview and Instructions

### 1. NewsRoom

The NewsRoom dataset is used for news summarization and language modeling.

* **Download:** Obtain the dataset from the [official Newsroom website](https://lil.nlp.cornell.edu/newsroom/index.html).
* **Processing:** After downloading, process the dataset using the [`create_monthly_dataset.py`](https://github.com/divyam3897/TG/blob/main/time_vectors/create_newsroom_monthly.py).

### 2. Wilds-Time

* **Installation:** Install the `wildtime` package using pip:
    ```bash
    pip install wildtime==1.1.3
    ```
* **Dataset Access:** The datasets within Wilds-Time can be downloaded and prepared using scripts provided within the `wildtime` package.

## Model Training and Evaluation

### 1. NewsRoom

* **Training:** From the project root, run [`time_vectors/experiment_scripts/finetune_month_models.sh`](time_vectors/experiment_scripts/finetune_month_models.sh) (monthly fine-tuning on NewsRoom splits):
    ```bash
    cd time_vectors/experiment_scripts
    bash finetune_month_models.sh
    ```

* **Evaluation:** After training, run [`time_vectors/experiment_scripts/run_eval_month_summ.sh`](time_vectors/experiment_scripts/run_eval_month_summ.sh):
    ```bash
    cd time_vectors/experiment_scripts
    bash run_eval_month_summ.sh
    ```

### 2. Wilds-Time Datasets

Each dataset has a script in `wilds_time/eval-stream/` that trains every method with multiple seeds and evaluates parameter aggregation strategies:

```bash
cd wilds_time

bash eval-stream/yearbook.sh
bash eval-stream/huffpost.sh
bash eval-stream/fmow.sh
bash eval-stream/arxiv.sh
```

# Contributing

We'd love to accept your contributions to this project. Please feel free to open an issue, or submit a pull request as necessary. If you have implementations of this repository in other ML frameworks, please reach out so we may highlight them here.


## Acknowledgements

The code is based on [Time vectors](https://github.com/KaiNylund/lm-weights-encode-time) and [Wild-Time](https://github.com/huaxiuyao/Wild-Time). 
We thank the authors for their amazing work and releasing the code base.

## License

This codebase is released under [MIT License](https://github.com/divyam3897/TG/blob/main/LICENSE).

## 📌 Citation

If you find this paper useful, please consider staring 🌟 this repo and citing 📑 our paper:

```bibtex
@inproceedings{
madaan2026temporal,
title={Temporal Generalization: A Reality Check},
author={Divyam Madaan and Sumit Chopra and Kyunghyun Cho},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=Wz0ILlbh9U}
}
```
