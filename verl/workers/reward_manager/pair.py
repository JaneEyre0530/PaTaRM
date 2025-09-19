from collections import defaultdict

import torch
from verl import DataProto
from verl.utils.reward_score import _default_compute_score


class PairRewardManager:
    """Reward manager for multi-response pair batches."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key='data_source'):
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or _default_compute_score
        self.reward_fn_key = reward_fn_key

    def __call__(self, data: DataProto, return_dict=False):
        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        already_print_data_sources = {}

        # 1. Group by (source, id) and record original index
        pair_dict = defaultdict(lambda: {"chosen": [], "rejected": [], "chosen_idx": [], "rejected_idx": []})
        d = data.non_tensor_batch['extra_info']
        for i, item in enumerate(d):
            source = item.get('source', '')
            id_value = item['id']
            flag = item['flag']  # 'chosen' or 'rejected'

            if flag not in ['chosen', 'rejected']:
                print(f"[WARN] Unknown flag {flag} at index {i}, source {source}, id {id_value}")
                continue

            pair_dict[(source, id_value)][flag].append(data[i])
            pair_dict[(source, id_value)][f"{flag}_idx"].append(i)
        # 2. Iterate through each pair
        for (source, id_value), info in pair_dict.items():
            if not info["chosen"] or not info["rejected"]:
                print(f"[ERROR] Missing pair for source {source}, id {id_value}")
                continue
            # breakpoint()
            # 3. Build all response strings within the pair
            chosen_strs = [self.extract_valid_response(item)[0] for item in info["chosen"]]
            rejected_strs = [self.extract_valid_response(item)[0] for item in info["rejected"]]

            chosen_gts = [item.non_tensor_batch['reward_model']['ground_truth'] for item in info["chosen"]]
            rejected_gts = [item.non_tensor_batch['reward_model']['ground_truth'] for item in info["rejected"]]

            data_source = info["chosen"][0].non_tensor_batch[self.reward_fn_key]
            # 4. Calculate pair reward in one go
            # [Modified] Pass list directly to compute_score instead of looping individual calls
            scores_dict = self.compute_score(
                data_source=data_source,
                solution_str={"chosen":chosen_strs,"rejected":rejected_strs},
                ground_truth={"chosen":chosen_gts,"rejected":rejected_gts},
                extra_info=None,
            )
            scores = scores_dict["score"]

            # [Modified] compute_score returns [{"score": ...}, ...]
            # chosen + rejected quantities correspond one-to-one with scores
            all_items = info["chosen"] + info["rejected"]
            all_indices = info["chosen_idx"] + info["rejected_idx"]

            for score, idx, item in zip(scores, all_indices, all_items):
                valid_len = item.batch['attention_mask'][item.batch['prompts'].shape[-1]:].sum()
                reward_tensor[idx, valid_len - 1] = score
            # Print sample
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0
            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                for s in chosen_strs + rejected_strs:
                    print(s)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        else:
            return reward_tensor

    def extract_valid_response(self, data_item):
        prompt_ids = data_item.batch['prompts']
        prompt_len = prompt_ids.shape[-1]
        valid_prompt_len = data_item.batch['attention_mask'][:prompt_len].sum()

        response_ids = data_item.batch['responses']
        valid_response_len = data_item.batch['attention_mask'][prompt_len:].sum()
        valid_response_ids = response_ids[:valid_response_len]

        response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
        return response_str, valid_response_len
``