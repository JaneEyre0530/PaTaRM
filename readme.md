# PaTaRM: Bridging Pairwise and Pointwise Signals via Preference-Aware Task-Adaptive Reward Modeling

[![arXiv](https://img.shields.io/badge/arXiv-2510.24235-b31b1b.svg)](https://arxiv.org/abs/2510.24235)
[![HuggingFace](https://img.shields.io/badge/🤗%20HuggingFace-PaTaRM-yellow)](https://huggingface.co/AIJian/PaTaRM)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

## Overview

PaTaRM is a **Generative Reward Model (GRM)** designed for RLHF alignment. Existing GRMs face a fundamental trade-off: pairwise methods suffer from training-inference mismatch, while pointwise methods require expensive absolute rating annotations. PaTaRM resolves this by introducing two key components:

- **Preference-Aware Reward (PAR)**: enables robust pointwise training directly from readily available pairwise preference data, eliminating the need for explicit rating labels.
- **Task-Adaptive Rubric**: dynamically generates instance-specific evaluation criteria for precise, context-aware scoring.

PaTaRM achieves an **8.7% average improvement** on RewardBench and RMBench across Qwen3-8B/14B models, and boosts downstream RLHF performance by an average relative improvement of **13.6%** on IFEval and InFoBench.

## Models & Data

Model checkpoints and training data are available on HuggingFace:

| Resource | Link |
|----------|------|
| PaTaRM-8B | [AIJian/PaTaRM-8B](https://huggingface.co/AIJian/PaTaRM-8B) |
| PaTaRM-14B | [AIJian/PaTaRM-14B](https://huggingface.co/AIJian/PaTaRM-14B) |
| Training Data | [AIJian/PaTaRM](https://huggingface.co/AIJian/PaTaRM) |

## Repository Structure

This repository contains the training code built upon the [VERL framework](https://github.com/volcengine/verl).

```
PaTaRM/
├── verl/
│   ├── workers/reward_manager/   # Reward manager with pairwise support
│   └── trainer/
│       ├── main_ppo.py           # Pointwise training (PAR method)
│       └── main_ppo_pair.py      # Pairwise training
└── code_you_need_add/            # Modified library files for compatibility
```

## Key Modifications

**Reward Manager** (`verl/workers/reward_manager`): Added pairwise reward computation support to enable PAR-based pointwise training from preference pairs.

**Training Scripts**:
- `verl/trainer/main_ppo.py` — Pointwise training using preference pairs (our PAR method)
- `verl/trainer/main_ppo_pair.py` — Pairwise training baseline

## Getting Started

**1. Install the base VERL framework**
```bash
git clone https://github.com/volcengine/verl
cd verl
pip install -e .
```

**2. Apply PaTaRM modifications**
```bash
# Replace necessary library files
cp -r code_you_need_add/* <your_python_lib_path>/
```

**3. Prepare training data**

Download the training data from [HuggingFace](https://huggingface.co/AIJian/PaTaRM) and construct prompts using the Task-Adaptive Rubric template:

```bash
# Pointwise mode (PAR method)
python data_process.py --input_file mix_41.7k.jsonl --mode point

# Pairwise mode
python data_process.py --input_file mix_41.7k.jsonl --mode pair
```

**4. Start training**
```bash
# Pointwise training (recommended)
bash scripts/train_ppo_point.sh

# Pairwise training
bash scripts/train_ppo_pair.sh
```

## Citation

```bibtex
@misc{jian2026patarmbridgingpairwisepointwise,
      title={PaTaRM: Bridging Pairwise and Pointwise Signals via Preference-Aware Task-Adaptive Reward Modeling}, 
      author={Ai Jian and Jingqing Ruan and Xing Ma and Dailin Li and Weipeng Zhang and Ke Zeng and Xunliang Cai},
      year={2026},
      eprint={2510.24235},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2510.24235}, 
}
```

## License

This project is licensed under the Apache 2.0 License.
