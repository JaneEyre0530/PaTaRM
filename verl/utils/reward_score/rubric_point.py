import re
from typing import List, Optional, Dict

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
# 2. Accuracy reward pair
# -------------------------
def compute_accuracy_reward_pair(
    chosen_scores: List[Optional[float]],
    rejected_scores: List[Optional[float]]
) -> Dict[str, List[float]]:
    """
    Calculate accuracy reward based on pairs.
    - chosen with answer → compare with average of rejected with answer, reward 1.3 if higher than average
    - rejected with answer → compare with average of chosen with answer, reward 1.3 if lower than average
    - if opponent has no answer → use own score
    """
    chosen_has_answer = [s is not None for s in chosen_scores]
    rejected_has_answer = [s is not None for s in rejected_scores]
    # breakpoint()
    chosen_rewards = [0.0] * len(chosen_scores)
    rejected_rewards = [0.0] * len(rejected_scores)

    if any(chosen_has_answer) and any(rejected_has_answer):
        chosen_mean = sum([s for s in chosen_scores if s is not None]) / max(1, sum(chosen_has_answer))
        rejected_mean = sum([s for s in rejected_scores if s is not None]) / max(1, sum(rejected_has_answer))

        # chosen reward
        for i, s in enumerate(chosen_scores):
            if s is None:
                chosen_rewards[i] = 0
            elif not rejected_has_answer:
                chosen_rewards[i] = s/10
            elif s > rejected_mean:
                chosen_rewards[i] = 1.3
            else:
                chosen_rewards[i] = 0
                
        # rejected reward
        for i, s in enumerate(rejected_scores):
            if s is None:
                rejected_rewards[i] = 0.0
            elif not chosen_has_answer:
                rejected_rewards[i] = 1-s/10
            elif s < chosen_mean:
                rejected_rewards[i] = 1.3
            else:
                rejected_rewards[i] = 0

    return {"chosen": chosen_rewards, "rejected": rejected_rewards}

# -------------------------
# 3. compute_score interface modification
# -------------------------
def compute_score(solution_str: str, ground_truth: Optional[str] = None, extra_info: Optional[dict] = None) -> dict:

    # Extract data from pairs
    chosen_solutions = solution_str["chosen"]
    rejected_solutions = solution_str["rejected"]
    chosen_ground_truths = ground_truth.get("chosen_gts", [None] * len(chosen_solutions))
    rejected_ground_truths = ground_truth.get("rejected_gts", [None] * len(rejected_solutions))

    # 1. format reward
    chosen_format = [compute_format_reward(s) for s in chosen_solutions]
    rejected_format = [compute_format_reward(s) for s in rejected_solutions]

    def extract_score(s):
        match = re.search(r"<answer>(.*?)</answer>", s, re.DOTALL)
        if not match:
            return None, 0.0  # No answer
        try:
            val = float(match.group(1).strip())
            # ✅ Limit to [0, 10]
            if 0 <= val <= 10:
                return val, 0.0
            else:
                return None, -1  # Invalid answer, penalty
        except ValueError:
            return None, -1      # Invalid format

    chosen_extracted = [extract_score(s) for s in chosen_solutions]
    rejected_extracted = [extract_score(s) for s in rejected_solutions]

    # 2. accuracy reward
    chosen_accuracy_base = [val for val, _ in chosen_extracted]
    rejected_accuracy_base = [val for val, _ in rejected_extracted]

    # ✅ Add penalty for invalid answers directly to format reward
    chosen_format = [f + penalty for f, (_, penalty) in zip(chosen_format, chosen_extracted)]
    rejected_format = [f + penalty for f, (_, penalty) in zip(rejected_format, rejected_extracted)]

    acc_rewards = compute_accuracy_reward_pair(chosen_accuracy_base, rejected_accuracy_base)

    # 3. Final reward = format + accuracy
    chosen_final = [f + a for f, a in zip(chosen_format, acc_rewards['chosen'])]
    rejected_final = [f + a for f, a in zip(rejected_format, acc_rewards['rejected'])]

    # 4. Return dictionary corresponding to rollout
    return {
        "score": chosen_final+rejected_final
    }
``