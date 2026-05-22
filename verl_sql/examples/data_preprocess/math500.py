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
"""Preprocess the MATH-500 dataset to parquet format.

This script exports HuggingFaceH4/MATH-500 to the RL parquet schema used by VERL:
- data_source
- prompt (list of {role, content})
- reward_model.ground_truth
- extra_info

The rule-based scorer routes by data_source and uses math_reward.compute_score,
which extracts the final answer from \\boxed{} in the model output. Therefore,
ground_truth should be the plain answer string from the dataset.
"""

import argparse
import os

import datasets

try:
    from verl.utils.hdfs_io import copy, makedirs
except Exception:  # pragma: no cover
    copy = None
    makedirs = None


def _build_instruction() -> str:
    return "Let's think step by step and output the final answer within \\boxed{}."


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=None)
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--local_dataset_path", default=None, help="The local path to the raw dataset, if it exists.")
    parser.add_argument(
        "--local_save_dir",
        default="~/data/math500",
        help="The save directory for the preprocessed dataset.",
    )

    args = parser.parse_args()

    data_source = "HuggingFaceH4/MATH-500"
    local_dataset_path = args.local_dataset_path

    if local_dataset_path is not None:
        dataset = datasets.load_dataset(local_dataset_path)
    else:
        dataset = datasets.load_dataset(data_source)

    if "test" in dataset:
        splits = {"test": dataset["test"]}
    else:
        splits = {split_name: split_dataset for split_name, split_dataset in dataset.items()}

    instruction_following = _build_instruction()

    def make_map_fn(split):
        def process_fn(example, idx):
            problem = example.pop("problem", None)
            solution = example.pop("solution", None)
            answer = example.pop("answer", None)
            subject = example.pop("subject", None)
            level = example.pop("level", None)
            unique_id = example.pop("unique_id", None)

            question = f"{problem} {instruction_following}" if problem is not None else instruction_following
            ground_truth = answer if answer is not None else solution

            data = {
                "data_source": data_source,
                "prompt": [{"role": "user", "content": question}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": ground_truth},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "unique_id": unique_id,
                    "subject": subject,
                    "level": level,
                    "answer": answer,
                    "solution": solution,
                    "problem": problem,
                },
            }
            return data

        return process_fn

    local_save_dir = args.local_dir
    if local_save_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    else:
        local_save_dir = args.local_save_dir

    local_dir = os.path.expanduser(local_save_dir)
    os.makedirs(local_dir, exist_ok=True)

    for split_name, split_dataset in splits.items():
        mapped = split_dataset.map(function=make_map_fn(split_name), with_indices=True)
        mapped.to_parquet(os.path.join(local_dir, f"{split_name}.parquet"))

    if args.hdfs_dir is not None:
        if makedirs is None or copy is None:
            raise RuntimeError(
                "hdfs_dir is provided but verl.utils.hdfs_io is not available in this environment. "
                "Please run this script under the VERL runtime or omit --hdfs_dir."
            )

        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)
