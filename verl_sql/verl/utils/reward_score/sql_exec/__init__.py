import re
from typing import Dict, Tuple, Optional
import json
import random
from .unitest import modify_code, get_unittest_reward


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

def get_score(gt, pred):
    prompt = gt.get('prompt',None)
    sql_gt = gt.get('sql_gt',None)
    python_gt = gt.get('python_gt',None)
    base_time = gt.get('base_time',None)
    dataset_id = gt.get('dataset_id',None)
    gt_exec = gt.get('gt_exec',None)
    gold = gt.get('response',None)
    pred_exec = gt.get('pred_exec',None)
    gold_modify = modify_code(gold,base_time,gt_exec)
    pred_modify = modify_code(pred,base_time,pred_exec)
    try:
        msg,score,gt_df,pred_df = get_unittest_reward(int(dataset_id),gold_modify,pred_modify,gt_type=gt_exec,pred_type=pred_exec)
    except Exception as e:
        print(e)
        return 0
    print(f"dataset_id:\n{dataset_id}\ngt:\n{gold}\npred:{pred}\nscore:{score}\nmsg:{msg}\n")
    return score

def compute_score(solution_str: str, 
                 ground_truth: dict,
                 format_reward: int = 0.5,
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

    tap = 0. #random.random()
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
            print(f"  Expected: {solution_gt.get('response', None)}")
            print(f"  Predicted: {answer_text}")
        answer_score = get_score(solution_gt, answer_text)
        
        # if pred_status == gt_status:
        #     answer_score = 2
        #     print("  Content validation: FULL MATCH")
        # else:
        #     answer_score = -1.5
        #     print("  Content validation: MISMATCH")
    else:
        answer_score = -0.25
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