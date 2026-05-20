import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from copy import deepcopy
# 定义模型路径和权重系数

new_state_dict = {}
model_dirs = ['/mnt/bn/boxiao-test/lf_code/rl_train/long_cot/model/sql_grpo_32b_sandbox_mix_more_length_0/hf_ckpt_80','/mnt/bn/boxiao-test/lf_code/rl_train/long_cot/model/sql_grpo_32b_sandbox_mix_more_length_0/hf_ckpt_120','/mnt/bn/boxiao-test/lf_code/rl_train/long_cot/model/sql_grpo_32b_sandbox_mix_more_length_0/hf_ckpt']
alpha = 1/len(model_dirs)
output_dir = '/mnt/bn/boxiao-test/lf_code/rl_train/long_cot/model/sql_grpo_32b_sandbox_mix_more_length_0/merge_model'
# alpha = 0.9  # 第一个模型的权重系数，第二个模型的权重系数为 1 - alpha
tokenizer = AutoTokenizer.from_pretrained(model_dirs[0])
# 加载两个模型
for model in model_dirs:
    model_1 = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16)

    # 获取两个模型的状态字典
    state_dict_1 = deepcopy(model_1.state_dict())

    # 创建一个新的状态字典用于保存加权平均后的权重

    # 遍历状态字典，对每个权重进行加权平均
    for key in state_dict_1.keys():
        if key in new_state_dict:
            # 加权平均
            new_state_dict[key] = alpha * state_dict_1[key] + new_state_dict[key]
        else:
            # 如果某个键只存在于一个模型中，直接使用该模型的权重
            new_state_dict[key] = alpha *state_dict_1[key]
    del state_dict_1

# 将加权平均后的状态字典加载到新模型中
model_1.load_state_dict(new_state_dict)

# 保存新模型的权重
output_dir = output_dir+f'/{alpha}'
model_1.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print(f"新模型权重已保存到 {output_dir}")


