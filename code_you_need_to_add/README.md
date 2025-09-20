# PairRandomSampler README

## Overview

This repository contains a custom `PairRandomSampler` implementation that extends PyTorch's data sampling functionality to handle paired data sampling. This sampler is specifically designed for scenarios where data must be sampled in pairs to maintain data integrity, such as in preference learning or paired comparison tasks.

## What is PairRandomSampler?

`PairRandomSampler` is a custom PyTorch sampler that samples elements randomly in pairs. Unlike the standard `RandomSampler` that samples individual elements, this sampler ensures that data pairs (e.g., chosen/rejected pairs in RLHF training) are sampled together as a unit.

## Key Features

- **Pair-wise Sampling**: Samples data in pairs (0,1), (2,3), (4,5), etc.
- **Random Shuffling**: Randomly shuffles the pairs while maintaining pair integrity
- **Replacement Support**: Supports both sampling with and without replacement
- **Even Dataset Requirement**: Automatically handles odd-sized datasets by dropping the last element
- **Generator Support**: Supports custom random generators for reproducible sampling

## Installation Instructions

1. Locate your PyTorch installation directory:
   python -c "import torch; print(torch.__file__)"
Navigate to the sampler.py file:

2.Navigate to the sampler.py file:
cd /path/to/your/python/lib/python3.10/site-packages/torch/utils/data/

3. Copy the PairRandomSampler class into the sampler.py file:
cp sampler.py sampler.py.backup

Add the PairRandomSampler class to the sampler.py and __init__.py file(to register PairSampler) by copying the code from the code_you_need_to_add folder.

