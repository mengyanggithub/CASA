""" Preprocess dataset for knights and knaves logic task """

import os
from datasets import Dataset, load_dataset
from tqdm import tqdm
from verl.utils.hdfs_io import copy, makedirs
import argparse
import json
from transformers import AutoTokenizer
import jsonlines
import pandas as pd
from datasets import disable_caching
disable_caching()

def make_prefix(dp, template_type, tokenizer):
    quiz = dp['messages']
    if template_type == 'base':
        prefix = f"""The user asks a question, and the Assistant solves it.The assistant first thinks about the reasoning process in the mind and then provides the user with the final answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>. Now the user asks you to solve a logical reasoning problem. After thinking, when you finally reach a conclusion, clearly state the identity of each character within <answer> </answer> tags. List the identity of each person one by one, for example, <answer> (1) Zoey is a knight\n(2) Oliver is a knight\n(3)... </answer>.\n\nUser:{quiz}\nAssistant: <think>"""
    elif template_type == 'qwen-instruct':
        # prefix = f"""<|im_start|>system\nYou are a helpful assistant. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and<answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>.  Now the user asks you to solve a logical reasoning problem. After thinking, when you finally reach a conclusion, clearly state the identity of each character within <answer> </answer> tags. i.e., <answer> (1) Zoey is a knight\n(2) ... </answer>.\n<|im_end|>\n<|im_start|>user\n{quiz}\n<|im_end|>\n<|im_start|>assistant\n<think>"""
        prefix = tokenizer.apply_chat_template(quiz,tokenize=False,add_generation_prompt=True)
    return prefix

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='/mnt/bn/boxiao-test/lf_code/rl_train/long_cot/data/sql_unittest/')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--data_path', default='/mnt/bn/boxiao-test/lf_code/rl_train/long_cot/data/old_sanbox_to_new.jsonl')
    parser.add_argument('--prefix', default='_old_box')
    parser.add_argument('--train_size', type=int, default=80000)
    parser.add_argument('--test_size', type=int, default=20)
    parser.add_argument('--template_type', type=str, default='qwen-instruct')
    parser.add_argument('--base_model', type=str, default='/mnt/bn/boxiao-test/data/model/deepseek-r1/DeepSeek-R1-Distill-Qwen-32B')
    parser.add_argument('--cutoff_len', type=int, default=1500)
    
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    
    data_source = 'text2sql_sandbox'
    TRAIN_SIZE = args.train_size
    TEST_SIZE = args.test_size
    print(args.data_path)
    # Load custom Parquet dataset
    def gen_from_json(path):
        with jsonlines.open(path,'r') as f:
            for line in f:
                yield line

    raw_dataset = Dataset.from_generator(gen_from_json, gen_kwargs={'path': args.data_path})
    print(len(raw_dataset))

    if len(raw_dataset) < TRAIN_SIZE + TEST_SIZE:
        TRAIN_SIZE=len(raw_dataset)-TEST_SIZE
        TEST_SIZE=TEST_SIZE
    train_dataset = raw_dataset.select(range(TRAIN_SIZE))
    test_dataset = raw_dataset.select(range(TRAIN_SIZE, TRAIN_SIZE + TEST_SIZE))

    def make_map_fn(split):
        def process_fn(example, idx):
            # question = make_prefix(example, template_type=args.template_type, tokenizer=tokenizer)
            # solution = {
            #     "solution_text_format": example['solution_text_format'],
            #     "statements": example['statements']
            # }
            msg = example['messages']
            del example['messages']
            # print(example['schema_list'])
            example['fix_table_name'] = f'table_{split}{args.prefix}_{idx}'
            data = {
                "data_source": data_source,
                'prompt': msg, 
                "ability": "logic",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": example
                },
                "extra_info": {
                    'split': split,
                    'index': idx,
                }
            }
            return data
        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn('train'), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn('test'), with_indices=True)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    # Create local directory if not exists
    os.makedirs(os.path.expanduser(local_dir), exist_ok=True)

    train_dataset.to_parquet(os.path.join(local_dir, f'train_text2sql_sb{args.prefix}.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, f'test_text2sql_sb{args.prefix}.parquet'))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_dir, dst=hdfs_dir)
    train_dataset.cleanup_cache_files()
    test_dataset.cleanup_cache_files()