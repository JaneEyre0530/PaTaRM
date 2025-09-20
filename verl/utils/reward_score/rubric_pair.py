import re
from typing import Optional

# -------------------------
# 1. Format reward
# -------------------------
def compute_format_reward(solution_str: str) -> float:
    """
    Check the tag order in the output string and score based on the order.
    The order must be <think></think>, <generate_rubrics></generate_rubrics>, <eval></eval>, <answer></answer>
    Content is allowed between tags.
    """
    # Correct tag sequence
    tag_sequence = ["<think>", "</think>", "<generate_rubrics>", "</generate_rubrics>", "<eval>", "</eval>", "<answer>", "</answer>"]
    
    # Extract all tags
    tag_matches = re.findall(r"</?think>|</?generate_rubrics>|</?eval>|</?answer>", solution_str)

    # Check if extracted tags appear in the preset order
    if tag_matches == tag_sequence:
        return 0  # Correct order, give full score
    else:
        return -1.5  # Incorrect order, no score

# -------------------------
# 2. Accuracy reward
# -------------------------
def compute_accuracy_reward(
    solution_str: str,
    ground_truth: Optional[str]
) -> float:
    """
    Calculate accuracy reward based on single solution and ground_truth.
    - Compare <answer> content in solution with ground_truth, exact match rewards 1.3
    """
    # Extract content from <answer> tag
    match = re.search(r"<answer>(.*?)</answer>", solution_str, re.DOTALL)
    if not match:
        return -1  # If no <answer> tag, return illegal answer penalty

    solution = match.group(1).strip().upper()  # Get and convert to uppercase

    # # Check if answer is valid
    # if solution not in ['A', 'B']:
    #     return -1.0  # Illegal answer penalty
    # Check if answer is valid - exact match
    if solution != 'A' and solution != 'B':
        return -1.0  # Illegal answer penalty


    # Calculate accuracy reward
    reward = 0.0
    if solution == ground_truth:
        reward = 1.3  # Exact match reward 1.3
    return reward

# -------------------------
# 3. compute_score interface modification
# -------------------------
def compute_score(solution_str: str, ground_truth: Optional[str] = None, extra_info: Optional[dict] = None) -> dict:
    """
    Calculate final reward score
    """
    # If no ground_truth is passed, use empty string as default
    ground_truth = ground_truth if ground_truth else ""

    # 1. format reward
    format_reward = compute_format_reward(solution_str)

    # 2. accuracy reward
    accuracy_reward = compute_accuracy_reward(solution_str, ground_truth)

    # Final reward = format + accuracy
    final_reward = format_reward + accuracy_reward

    # Return final reward
    return final_reward
