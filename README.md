# TaPoRM Training Code

This repository contains the training code for our TaPoRM model, built upon the VERL framework.

## Overview

Our implementation is based on the [VERL framework](https://github.com/volcengine/verl) with key modifications to support both pointwise and pairwise reward modeling approaches.

## Key Modifications

### Reward Manager Enhancement
- **Location**: `verl/workers/reward_manager`
- **Changes**: Added pairwise reward computation support to the existing reward manager

### Training Scripts
- **Pointwise Training**: `verl/trainer/main_ppo.py`
  - Standard PPO training with pointwise reward signals
- **Pairwise Training**: `verl/trainer/main_ppo_pair.py` 
  - Modified PPO training supporting pairwise reward comparisons

### Library Dependencies
- **Location**: `code_you_need_add/`
- **Purpose**: Contains modified files that need to be replaced in your Python library installation to ensure compatibility with our modifications

## Getting Started

1. Install the base VERL framework
2. Replace the necessary library files from `code_you_need_add/`
3. Use the appropriate training script based on your reward modeling approach:
   - For pointwise: use`verl/trainer/main_ppo.py`
   - For pairwise: use`verl/trainer/main_ppo_pair.py`

