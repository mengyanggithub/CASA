import re
from typing import Dict, Tuple, Optional
import json
import random
import os
import pandas as pd
import io
from premsql.executors import SQLiteExecutor
import requests
import datetime

from decimal import Decimal
def date2string(df):
    for line in df:
        for idx, ele in enumerate(line):
            if isinstance(ele, datetime.date):
                line[idx] = str(ele)
            elif isinstance(ele, Decimal):
                line[idx] = float(ele)
            elif ele is None or ele=='none':
                line[idx] = '*' 
    return df

def get_eval_score(g_df,p_df, allow_permute=True,allow_g_subset_of_p_row=False,allow_p_subset_of_g_row=False,allow_g_subset_of_p_col=True,allow_p_subset_of_g_col=False,strict_order=None):
    appSecret="LmGX7MqQe4i4I9vb0L4MMZn8"
    response = requests.post(url="https://data.bytedance.net/evals/api/v2/token/jwtToken", headers={
    }, json={
        "appId": "9oPrhSCOoME8",
        "appSecret": appSecret
    })
    # g_df = g_df.fillna('none').replace([float('inf'), float('-inf')], 0)
    # p_df = p_df.fillna('none').replace([float('inf'), float('-inf')], 0)
    g_df = date2string(g_df)
    p_df = date2string(p_df)
    token = response.json()['accessToken']['token']
    params = {
        "g_df": g_df,
        "p_df": p_df,
    }
    user_id = "yangmeng.89" # 需要替换成真实用户的邮箱
    retry_time = 3
    while retry_time > 0:
        try:
            response = requests.request(
                'POST',
                "https://data.bytedance.net/evals/api/v2/openAPI/function/callFunction",
                headers={
                    'Project': 'io_algo_openapi',
                    'Authorization': token,
                    'X-User-Id': user_id,
                },
                json={
                    "functionId": "666",
                    "projectId": "io_algo_openapi",
                    "params": params,
                },
                timeout=50,
            )
        except Exception as e:
            print('get_score error')
            print(p_df)
            print(e)
            retry_time-=1
            continue
        if response.json().get('data') is not None and 'score' in response.json().get('data'):
            break
        else:
            retry_time-=1
            continue
    if retry_time == 0:
        return 0
    return response.json()["data"]["score"]


def extract_sql_from_markdown(markdown_text):
    # 定义正则表达式模式
    pattern = r'<sql>(.*?)</sql>'

    # 使用re.DOTALL标志来匹配跨越多行的内容
    matches = re.findall(pattern, markdown_text, re.DOTALL)

    # 去除每个匹配结果的前后空白字符
    json_strings = matches[-1].strip()

    return json_strings

def extract_sql_from_markdown_2(markdown_text):
    # 定义正则表达式模式
    pattern = r'```sql(.*?)```'

    # 使用re.DOTALL标志来匹配跨越多行的内容
    matches = re.findall(pattern, markdown_text, re.DOTALL)

    # 去除每个匹配结果的前后空白字符
    json_strings = matches[-1].strip()

    return json_strings

def extract_solution(solution_str: str) -> Tuple[Optional[str], str]:
    """Extracts the final answer from the model's response string.
    
    Args:
        solution_str: Raw response string from the language model
        
    Returns:
        Tuple containing (extracted_answer, processed_string)
    """
    # Split response to isolate assistant output
    if "<｜Assistant｜>" in solution_str:
        processed_str = solution_str.rsplit("<｜Assistant｜>", 1)[1]
    elif "<|im_start|>assistant" in solution_str:
        processed_str = solution_str.rsplit("<|im_start|>assistant", 1)[1]
    else:
        if solution_str.strip().startswith('<think>'):
            processed_str = solution_str.strip()
        else:
            print("[Error] Failed to locate model response header")
            return None, solution_str

    try:
        answer_text = processed_str.split('</think>')[1].strip()
        answer_text = extract_sql_from_markdown(answer_text)
    except:
        try:
            answer_text = processed_str.split('</think>')[1].strip()
            answer_text = extract_sql_from_markdown_2(answer_text)
        except:
            print("[Error] Failed to parse sql text")
            return None, processed_str

    # Extract final answer using XML-style tags
    # answer_pattern = r'<answer>(.*?)</answer>'
    # matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))
    
    # if not matches:
    #     print("[Error] No valid answer tags found")
    #     return None, processed_str
        
    # final_answer = matches[-1].group(1).strip()
    return answer_text, processed_str

def parse_model_answer(answer_text: str, expected_names: list) -> Optional[Dict[str, str]]:
    """Parses model's answer text into status dictionary.
    
    Args:
        answer_text: Text extracted from model's <answer> tags
        expected_names: List of character names requiring identification
        
    Returns:
        Dictionary mapping character names to predicted roles, or None if incomplete
    """
    status_dict = {}
    print("\n[Model Answer Parsing]")
    print(f"  Expected characters: {expected_names}")
    
    for name in expected_names:
        pattern = re.compile(
            rf'\b{re.escape(name)}\b.*?\b(knight|knave)\b', 
            re.IGNORECASE
        )
        match = pattern.search(answer_text)
        
        if match:
            role = match.group(1).lower()
            status_dict[name] = role
            print(f"  Found: {name} → {role}")
        else:
            print(f"  [Error] Missing identification for {name}")
            return None
    
    return status_dict

def validate_response_structure(processed_str: str) -> bool:
    """Performs comprehensive validation of response structure.
    
    Args:
        processed_str: Processed response string from the model
        
    Returns:
        Boolean indicating whether all formatting requirements are met
    """
    print("\n[Structure Validation]")
    validation_passed = True

    # if not processed_str.endswith('```'):
    #     validation_passed = False
    #     return validation_passed

    # Check required tags
    tags = {
        'think_start': ('<think>', 1),
        'think_end': ('</think>', 1),
        'answer_start': ('<sql>', 1),
        'answer_end': ('</sql>', 1),
    }

    positions = {}
    for tag_name, (tag_str, expected_count) in tags.items():
        if 'answer' in tag_name:
            if '</think>' in processed_str:
                new_string = processed_str.split('</think>', 1)[1]
            else:
                new_string = processed_str
            count = new_string.count(tag_str)
            positions[tag_name] = pos = new_string.find(tag_str)
        else:
            count = processed_str.count(tag_str)
            positions[tag_name] = pos = processed_str.find(tag_str)
        
        print(f"  {tag_str}: count={count}, position={pos}")
        
        if count != expected_count:
            print(f"  [Error] {tag_str} appears {count} times (expected {expected_count})")
            validation_passed = False
            return validation_passed

    # Verify tag order
    if (positions['think_start'] > positions['think_end']) or (positions['answer_start'] > positions['answer_end']):
        print("  [Error] Incorrect tag order: Expected <think>...</think><sql>..</sql>\n")
        validation_passed = False
        return validation_passed
    else:
        print("  Tag sequence validation passed")

    return validation_passed

def get_score(gt, pred, sql_runner):
    fix_table_name = gt.get('fix_table_name',None)
    table_name = gt.get('table_name',None)
    time_info = gt.get('time_info',None)
    gt_df = gt.get('gt_df',None)
    try:
        gt_df = pd.read_csv(io.StringIO(gt_df))
        pred_df = sql_runner(pred,table_name,fix_table_name,excute_time=time_info)
        if pred_df is None:
            return 0
        if len(pred_df) == 0 or len(pred_df) != len(gt_df):
            return 0.3
    except Exception as e:
        print(e)
        return 0
    msg = None
    try:
        score = sql_runner.get_score(gt_df, pred_df)
        if score == -3:
            msg = 'pred 无法执行'
        elif score == -4:
            msg = 'pred 空值'
        elif score == -2:
            msg = 'pred 为零值'
        if score != 1:
            score = 0.3
        else:
            score*=2
            if len(pred_df.columns)>len(gt_df.columns):
                score -= 0.25
    except Exception as e:
        print(e)
        return 0.3
    if msg is not None:
        print(f"msg:{msg}\n")
    return score

def compute_score(solution_str: str, 
                 ground_truth: dict,
                 format_reward: int = 0.2,
                 sql_runner = None,
                 answer_reward: float = 1.0) :
    """Computes comprehensive score for model response.
    
    Args:
        solution_str: Raw model response string
        ground_truth: Dictionary containing ground truth data
        format_reward: Points awarded/deducted for format correctness
        answer_reward: Points awarded/deducted for answer correctness
        
    Returns:
        Total score (sum of format and answer rewards)
    """

    tap = random.random()*0.1
    if tap<=0.05:
        print("\n" + "="*80)
        print(" Processing New Sample ".center(80, '='))
    
    # Parse ground truth data
    # solution_text = ground_truth.get('solution_text_format', '')
    solution_gt = ground_truth
    # gt_status = parse_solution_text_format(solution_text)
    # expected_names = list(gt_status.keys())
    # print(f"[Ground Truth] Final identities: {solution_gt}")

    # Extract model answer
    answer_text, processed_str = extract_solution(solution_str)
    
    if tap<=0.05:
        print(f"[Model Answer] Extracted text: {answer_text}")
        print(f"\n[Model Response]\n{processed_str}")

    # Validate response structure
    format_correct = validate_response_structure(processed_str)
    format_score = format_reward if format_correct else -abs(format_reward)
    if tap<=0.05:
        print(f"\n  Format validation: {'PASS' if format_correct else 'FAIL'}")
        print(f"  Format score: {format_score}")

    # Validate answer content
    answer_score = 0

    if answer_text:
        if tap<=0.05:
            print(f"\n[Content Validation]")
            print(f"  Expected: {solution_gt.get('format_sql', None) or solution_gt.get('formal_sql', None)}")
            print(f"  Predicted: {answer_text}")
        db_id = ground_truth["db_id"]
        executor = SQLiteExecutor()
        db_path = ('/mnt/bn/databot-nlp/mlx/users/taowei/test/bird/bird/train/train_databases/' + db_id + '/' + db_id + '.sqlite')
        result = executor.execute_sql(sql=answer_text, dsn_or_db_path=db_path)
        if result['error'] is not None:
            answer_score = 0
        else:
            pred_df = json.loads(json.dumps(result['result']))
            gt_df = json.loads(ground_truth['gt_result'])
            if len(pred_df) != len(gt_df):
                answer_score = 0.3
            else:
                score = 0.3
                msg = None
                try:
                    score = get_eval_score(gt_df, pred_df)
                    if score == -3:
                        msg = 'pred 无法执行'
                    elif score == -4:
                        msg = 'pred 空值'
                    elif score == -2:
                        msg = 'pred 为零值'
                    if score != 1:
                        score = 0.3
                    else:
                        score*=2
                        # if len(pred_df.columns)>len(gt_df.columns):
                        #     score -= 0.25
                except Exception as e:
                    print(e)
                    score = 0.3
                if msg is not None:
                    print(f"msg:{msg}\n")
                answer_score = score
        # time_class = ground_truth.get('time_class', None)
        # if time_class is not None and time_class=='涉及时间范围|与当前时间有关':
        #     time_inf = ground_truth.get('time_info', None)
        #     if time_inf is not None:
        #         time_text = answer_text.replace(time_inf, '')
        #     else:
        #         time_text = answer_text
        #     if '2024-' in time_text or '2023-' in time_text or '2022-' in time_text or '2025-' in time_text:
        #         answer_score -= 0.25
        st_sql = solution_gt.get('format_sql', None) or solution_gt.get('formal_sql', None)
        if st_sql is not None and 'distinct' in st_sql:
            if 'distinct' not in answer_text.lower():
                answer_score -= 0.25
    else:
        answer_score = -0.5
        if tap<=0.05:
            print( "Fail to parse answer")

    if not format_correct:
        if tap<=0.05:
            print("\n[Content Validation] Skipped due to format errors or missing answer")

    total_score = format_score + answer_score
    if tap<0.05:
        print("\n" + "-"*80)
        print(f" Final Score ".center(80, '-'))
        print(f"  Format: {format_score}")
        print(f"  Answer: {answer_score}")
        print(f"  Total: {total_score}")
        print("="*80 + "\n")

    return total_score