# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from verl import DataProto
from verl.utils.reward_score import _default_compute_score
import torch
import math


class LengthRewardManager:
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, compute_score=None, max_penalty=None, ngram_size=None, max_len=None, use_length_scale=False, valid=False, offset_value=None) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or _default_compute_score
        self.max_penalty = max_penalty or -0.15
        self.max_len = max_len or 10000
        self.repetition_penalty_reward_fn = get_repetition_penality_reward(ngram_size=ngram_size or 35, max_penalty=self.max_penalty)
        if use_length_scale and offset_value!=0:
            self.length_cosine_scaled_reward_fn = get_cosine_scaled_reward(max_len=self.max_len, max_value_wrong=offset_value or 0.5, min_value_correct= -0.1*(offset_value or 0.5))
        else:
            self.length_cosine_scaled_reward_fn = None
        self.valid = valid

    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

            data_source = data_item.non_tensor_batch['data_source']

            extra_info = data_item.non_tensor_batch.get('extra_info', None)

            score = self.compute_score(
                data_source=data_source,
                solution_str=sequences_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )

            if not self.valid:
                if data_source == 'text2sql_sandbox' and self.length_cosine_scaled_reward_fn is not None:
                    if score>=2:
                        is_correct = 1
                    else:
                        is_correct = 0
                    score += self.length_cosine_scaled_reward_fn(valid_response_ids, is_correct)
                    
                ## repetition penalty reward
                score += self.repetition_penalty_reward_fn(valid_response_ids)

            reward_tensor[i, valid_response_length - 1] = score

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        return reward_tensor

def get_repetition_penality_reward(ngram_size: int, max_penalty: float) -> float:
    """
    Returns the repetition penalty reward for a given generation.
    """
    if max_penalty > 0:
        raise ValueError(f"max_penalty {max_penalty} should not be positive")

    def zipngram(text, ngram_size: int):
        words = text
        return zip(*[words[i:] for i in range(ngram_size)])

    def repetition_penalty_reward(completion, **kwargs) -> float:
        """
        reward function the penalizes repetitions
        ref implementation: https://github.com/eddycmu/demystify-long-cot/blob/release/openrlhf/openrlhf/reward/repetition.py

        Args:
            completion: response ids
        """

        completion = completion.tolist()

        if len(completion) < ngram_size:
            return 0

        ngrams = set()
        total = 0
        for ng in zipngram(completion, ngram_size):
            ngrams.add(' '.join([str(i) for i in ng]))
            total += 1

        scaling = 1 - len(ngrams) / total
        reward = scaling * max_penalty
        return reward

    return repetition_penalty_reward

def get_cosine_scaled_reward(
    min_value_wrong: float = 0,
    max_value_wrong: float = 0.5,
    min_value_correct: float = -0.5,
    max_value_correct: float = 0,
    max_len: int = 1000,
):
    print(max_value_wrong, min_value_wrong, max_value_correct, min_value_correct)
    def cosine_scaled_reward(completion, is_correct, **kwargs):
        """Reward function that scales based on completion length using a cosine schedule.

        Shorter correct solutions are rewarded more than longer ones.
        Longer incorrect solutions are penalized less than shorter ones.

        Args:
            completions: model completions
            solution: ground truth solution

        This function is parameterized by the following arguments:
            min_value_wrong: Minimum reward for wrong answers
            max_value_wrong: Maximum reward for wrong answers
            min_value_correct: Minimum reward for correct answers
            max_value_correct: Maximum reward for correct answers
            max_len: Maximum length for scaling
        """

        
        content = completion.tolist()
        gen_len = len(content)

        # Apply cosine scaling based on length
        progress = gen_len / max_len
        cosine = math.cos(progress * math.pi)

        if is_correct:
            min_value = min_value_correct
            max_value = max_value_correct
        else:
            # Swap min/max for incorrect answers
            min_value = max_value_wrong
            max_value = min_value_wrong

        reward = min_value + 0.5 * (max_value - min_value) * (1.0 + cosine)

        return reward

    return cosine_scaled_reward
