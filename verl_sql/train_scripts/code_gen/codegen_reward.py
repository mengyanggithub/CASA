from sophon_reward.reward.codeedit.rule_v2 import compute_score as origin_compute_score


def compute_score_v3_1(data_source: str, solution_str: str, ground_truth, extra_info=None):
    return origin_compute_score(data_source, solution_str, ground_truth, extra_info, generater_model= ["DeepSeek-V3.1-IO"])

def compute_score_GLM(data_source: str, solution_str: str, ground_truth, extra_info=None):
    return origin_compute_score(data_source, solution_str, ground_truth, extra_info, generater_model= ["GLM4.5"])

def compute_score_Qwen3(data_source: str, solution_str: str, ground_truth, extra_info=None):
    return origin_compute_score(data_source, solution_str, ground_truth, extra_info, generater_model= ["Qwen3-Coder"])