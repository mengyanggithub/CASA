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
    parser.add_argument('--data_path', default='/mnt/bn/databot-nlp/mlx/users/yangmeng.89/rl/chatbi_data/train_data/text_sql_沙盒20241210_dpofirst40_dposecond30_usedschema.parquet')
    parser.add_argument('--train_size', type=int, default=80000)
    parser.add_argument('--test_size', type=int, default=1)
    parser.add_argument('--template_type', type=str, default='qwen-instruct')
    parser.add_argument('--base_model', type=str, default='/mnt/bn/boxiao-test/data/model/deepseek-r1/DeepSeek-R1-Distill-Qwen-32B')
    parser.add_argument('--cutoff_len', type=int, default=1500)
    
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    
    data_source = 'text2sql'
    TRAIN_SIZE = args.train_size
    TEST_SIZE = args.test_size

    template = """你是一名擅长根据数据集编写SQL查询的数据分析师，今天是2024-08-08。
数据集定义：第一行是标题，后续是字段列表，``内是底表字段。
```
{schema}
```
注意点：
1.占比、百分比等比率值直接使用小数表示，无需乘以100等操作。
2.同环比问题可以通过使用临时表（CTE）分别计算基期和对比期的数据，最后再进行统一计算。
3.如果字段或枚举值与用户的查询无关，请勿使用。
4 时间规范
    4.1 如果需要推导时间，建议使用函数（如 date_sub、date_add 等）进行计算。
    4.2 “近 N 天\周\月\年”表示从昨天开始向前推 N 天\周\月\年。例如，“近 N 周”可表示为：
        `日期字段` BETWEEN date_sub(CURRENT_DATE, INTERVAL N WEEK) AND date_sub(CURRENT_DATE, INTERVAL 1 DAY)
    4.3 “近 N 季度”表示从当前日期所在的自然季度起，向前推 N 个完整季度。例如，“近 N 季度”可表示为：
        DATE_TRUNC('quarter', DATE(`日期字段`)) >= DATE_TRUNC('quarter', date_sub(CURRENT_DATE, INTERVAL N-1 QUARTER)) AND DATE(`日期字段`) < CURRENT_DATE
    4.4 如果按周、月、季度或年进行聚合，需基于自然周、自然月、自然季度或自然年来计算。时间范围需补全头部的周、月、季度或年，确保除最后一个时间段外，其余均为完整周期。例如“近N月，周粒度聚合”可以表示为：
        DATE_TRUNC ('week', DATE(`日期字段`)) between DATE_TRUNC ('week', date_sub(CURRENT_DATE,interval N month)) and DATE_TRUNC ('week', date_sub(CURRENT_DATE,interval 1 day))  and DATE(`日期字段`) < CURRENT_DATE

用户问题：
{question}

要求：
直接为上面的用户问题生成一个ANSI SQL, 并用<sql>...</sql>包围， 例如
<sql>
{{SQL}}
</sql>
"""

    # Load custom Parquet dataset
    def gen_from_parquet(path):
        c = 0
        t = pd.read_parquet(path)
        t = t.to_dict(orient='records')
        for line in t:
            c+=1
            prompt = template.format(schema=line['schema_info'], question=line['question'])
            if c==1:
                print(prompt)
            line['prompt'] = prompt
            yield line

    raw_dataset = Dataset.from_generator(gen_from_parquet, gen_kwargs={'path': args.data_path})
    print(len(raw_dataset))

    if len(raw_dataset) < TRAIN_SIZE + TEST_SIZE:
        TRAIN_SIZE=len(raw_dataset)-1
        TEST_SIZE=1
    train_dataset = raw_dataset.select(range(TRAIN_SIZE))
    test_dataset = raw_dataset.select(range(TRAIN_SIZE, TRAIN_SIZE + TEST_SIZE))

    def make_map_fn(split):
        def process_fn(example, idx):
            # question = make_prefix(example, template_type=args.template_type, tokenizer=tokenizer)
            # solution = {
            #     "solution_text_format": example['solution_text_format'],
            #     "statements": example['statements']
            # }
            msg = [{'role':'user','content':example['prompt']}]
            del example['prompt']
            data = {
                "data_source": data_source,
                # "prompt": [{
                #     "role": "user",
                #     "content": question,
                # }],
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

    train_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_dir, dst=hdfs_dir)