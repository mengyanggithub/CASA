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
"""
Preprocess the MATH-lighteval dataset to parquet format
"""

import argparse
import json
import os

import datasets
import pandas as pd
# from verl.utils.hdfs_io import copy, makedirs
import jsonlines
import random
from sophonpy.codeedit.utils import replace_vars, generate_whole_sql_code, extract_search_replace_pairs, is_target_code_valid

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--local_dataset_path", default='/mnt/bn/boxiao-test/code/CodeAgent/data/rl_data/yj_split/merge_shuf_20250909.jsonl', help="The local path to the raw dataset, if it exists.")
    parser.add_argument(
        "--local_save_dir", default="/mnt/bn/boxiao-test/code/CodeAgent/data/rl_data/yj_split/", help="The save directory for the preprocessed dataset."
    )
    parser.add_argument(
        "--is_create_table", default=False, action='store_true', help="Whether to create table"
    )

    args = parser.parse_args()
    local_dataset_path = args.local_dataset_path

    # 'lighteval/MATH' is no longer available on huggingface.
    # Use mirror repo: DigitalLearningGmbH/MATH-lighteval
    data_source = 'codegen'
    print(f"Loading the {data_source} dataset from {local_dataset_path}...", flush=True)

    prefix = 'create_table' if args.is_create_table else 'fix'

    raw_dataset = []
    with jsonlines.open(local_dataset_path, 'r') as f:
        for line in f:
            if not args.is_create_table and '<write_to_file>' in line['gt']:
                continue
            if args.is_create_table and '<write_to_file>' not in line['gt']:
                continue
            tmp = {}
            tmp['messages'] = line['messages']
            task_code = tmp['messages'][1]["content"].split("<target_code>")[1].split("</target_code>")[0].strip()
            tmp['task_code'] = task_code
            tmp['gt_code'] = line['code_after_update']
            tmp['question'] = tmp['messages'][1]["content"].split("[用户问题]")[1].strip()
            assert len(tmp['question']) > 0
            # assert len(task_code)>0, tmp['messages'][1]["content"]
            raw_dataset.append(tmp)

    print(len(raw_dataset))
    # with jsonlines.open(local_dataset_path.replace('messages.2', 'structured'), 'r') as f:
    #     for idx, line in enumerate(f):
    #         raw_dataset[idx]['task_code'] = line['tasks'][0]['code']
    #         raw_dataset[idx]['question'] = line['edits'][0]['question'].strip()
    #         _, gt_code = generate_whole_sql_code(raw_dataset[idx]['messages'][-1]['content'], raw_dataset[idx]['task_code'])
    #         raw_dataset[idx]['gt_code'] = gt_code
        

    # train_dataset = raw_dataset
    # test_dataset = dataset["test"]

    # add a row to each data item that represents a unique id
    def make_map_fn(split):
        def process_fn(example, idx):
            question = example.pop("question")
            task_code = example.pop("task_code")
            gt_code = example.pop("gt_code")
            msgs = example.pop("messages")
            for s in msgs:
                if 'mask' in s:
                    del s['mask']
            data = {
                "data_source": data_source,
                "prompt": msgs[:-1],
                "ability": "codegen",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": {
                            'task_code': task_code,
                            'question': question,
                            'gt_code': gt_code,
                        }
                    },
                "extra_info": {
                    'split': split,
                    'index': idx
                }
            }
            return data

        return process_fn

    # train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    # test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)
    train_dataset = []
    test_dataset = []
    random.seed(42)
    for idx, line in enumerate(raw_dataset):
        if random.random()<0.02:
            test_dataset.append(make_map_fn("test")(line, idx))
        else:
            train_dataset.append(make_map_fn("train")(line, idx))


    local_save_dir = args.local_save_dir

    local_dir = os.path.expanduser(local_save_dir)
    hdfs_dir = args.hdfs_dir

    train_df = pd.DataFrame(train_dataset)     
    train_df.to_parquet(os.path.join(local_dir, f'train_code_gen_from_yj_{prefix}.parquet'))
    test_df = pd.DataFrame(test_dataset)     
    test_df.to_parquet(os.path.join(local_dir, f'test_code_gen_from_yj_{prefix}.parquet'))

    # train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    # test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))
    # Save one example as JSON for reference
    example = train_dataset[0]
    with open(os.path.join(local_dir, f"train_code_gen_from_yj_{prefix}_example.json"), "w") as f:
        json.dump(example, f, indent=2, ensure_ascii=False)
    # example = test_dataset[0]
    # with open(os.path.join(local_dir, "test_example.json"), "w") as f:
    #     json.dump(example, f, indent=2)
    # if hdfs_dir is not None:
    #     makedirs(hdfs_dir)

    #     copy(src=local_dir, dst=hdfs_dir)
