import re
from typing import Dict, Tuple, Optional
import json
import random


def extract_json_from_markdown(markdown_text):
 # 定义正则表达式模式
 pattern = r'```json(.*?)```'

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
        print("[Error] Failed to locate model response header")
        return None, solution_str

    try:
        answer_text = processed_str.split('[ACTION INPUT]:')[1].strip()
        answer_text = extract_json_from_markdown(answer_text)
    except:
        print("[Error] Failed to parse json text")
        return None, processed_str

    # Extract final answer using XML-style tags
    # answer_pattern = r'<answer>(.*?)</answer>'
    # matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))
    
    # if not matches:
    #     print("[Error] No valid answer tags found")
    #     return None, processed_str
        
    # final_answer = matches[-1].group(1).strip()
    return answer_text, processed_str

# def parse_solution_text_format(solution_text: str) -> Dict[str, str]:
#     """Parses ground truth solution text into status dictionary.
    
#     Args:
#         solution_text: Formatted solution text from dataset
        
#     Returns:
#         Dictionary mapping character names to their roles (knight/knave)
#     """
#     status_dict = {}
#     print("\n[Ground Truth Parsing]")
    
#     for line in solution_text.split('\n'):
#         line = line.strip()
#         if not line:
#             continue
            
#         match = re.search(r'\b([A-Za-z]+)\b.*?\b(knight|knave)\b', line, re.IGNORECASE)
#         if match:
#             name, role = match.groups()
#             status_dict[name] = role.lower()
#             print(f"  Found: {name} → {role}")
#         else:
#             print(f"  [Warning] Unparseable line: '{line}'")
    
#     return status_dict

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
        'answer_start': ('[ACTION]: json', 1),
        'answer_end': ('[ACTION INPUT]:', 1)
    }

    positions = {}
    for tag_name, (tag_str, expected_count) in tags.items():
        count = processed_str.count(tag_str)
        positions[tag_name] = pos = processed_str.find(tag_str)
        
        print(f"  {tag_str}: count={count}, position={pos}")
        
        if count != expected_count:
            print(f"  [Error] {tag_str} appears {count} times (expected {expected_count})")
            validation_passed = False
            return validation_passed

    # Verify tag order
    if (positions['think_start'] > positions['think_end'] or
        positions['think_end'] > positions['answer_start'] or
        positions['answer_start'] > positions['answer_end']):
        print("  [Error] Incorrect tag order: Expected <think>...</think>[ACTION]: json\n[ACTION INPUT]:...")
        validation_passed = False
        return validation_passed
    else:
        print("  Tag sequence validation passed")

    return validation_passed

def validate_response_structure_no_cot(processed_str: str) -> bool:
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
        'answer_start': ('[ACTION]: json', 1),
        'answer_end': ('[ACTION INPUT]:', 1)
    }

    positions = {}
    for tag_name, (tag_str, expected_count) in tags.items():
        count = processed_str.count(tag_str)
        positions[tag_name] = pos = processed_str.find(tag_str)
        
        print(f"  {tag_str}: count={count}, position={pos}")
        
        if count != expected_count:
            print(f"  [Error] {tag_str} appears {count} times (expected {expected_count})")
            validation_passed = False
            return validation_passed

    # Verify tag order
    if positions['answer_start'] > positions['answer_end']:
        print("  [Error] Incorrect tag order: Expected [ACTION]: json\n[ACTION INPUT]:...")
        validation_passed = False
        return validation_passed
    else:
        print("  Tag sequence validation passed")

    return validation_passed

def compare_gt_pred(gt, pred):
    score = 0
    if not isinstance(pred, dict):
        return score
    for key in pred:
        if key not in ['tasks','status']:
            score-=0.15
    status = gt['status']['taskStatus']
    tasks = gt.get('tasks', None)
    pred_tasks = pred.get('tasks', None)
    if pred_tasks is not None and len(pred_tasks)>1:
        score-=0.5
    try:
        if 'status' in pred:
            for key in pred['status']:
                if key not in ['taskStatus','result']:
                    score-=0.15
            pred_status = pred['status'].get('taskStatus', None)
            if status in ['finished','abort']:
                if pred_status == status:
                    score += 1.0
                    if pred_tasks is None or len(pred_tasks)==0:
                        score += 1
                else:
                    score -= 1.0
            else:
                if pred_status == status:
                    score += 0.8
                    if pred_tasks is not None and len(pred_tasks)==1:
                        task = tasks[0]
                        pred_task = pred_tasks[0]
                        for key in pred_task:
                            if key not in ['taskId','toolId','args']:
                                score-=0.15
                        if pred_task.get('taskId',None) == task['taskId']:
                            score += 0.4
                        if pred_task.get('toolId',None) == task['toolId']:
                            score += 0.8
                            if pred_task.get('args',None) is not None:
                                args_keys = set(task['args'].keys())
                                pred_args_keys = set(pred_task['args'].keys())
                                if args_keys == pred_args_keys:
                                    score += 0.8
                else:
                    score -= 1.0
    except:
        return -0.5

    return score

def compute_score(solution_str: str, 
                 ground_truth: str,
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

    tap = random.random()
    if tap<=0.05:
        print("\n" + "="*80)
        print(" Processing New Sample ".center(80, '='))
    
    # Parse ground truth data
    # solution_text = ground_truth.get('solution_text_format', '')
    solution_gt = json.loads(ground_truth)
    # gt_status = parse_solution_text_format(solution_text)
    # expected_names = list(gt_status.keys())
    # print(f"[Ground Truth] Final identities: {solution_gt}")

    # Extract model answer
    answer_text, processed_str = extract_solution(solution_str)
    
    if tap<=0.05:
        print(f"[Model Answer] Extracted text: {answer_text}")
        print(f"\n[Model Response]\n{processed_str}")

    # Validate response structure
    if "<|im_start|>assistant" in solution_str:
        format_correct = validate_response_structure_no_cot(processed_str)
    else:
        format_correct = validate_response_structure(processed_str)
    format_score = format_reward if format_correct else -abs(format_reward)
    if tap<=0.05:
        print(f"\n  Format validation: {'PASS' if format_correct else 'FAIL'}")
        print(f"  Format score: {format_score}")

    # Validate answer content
    answer_score = 0
    if format_correct or answer_text:
        try:
            pred_status = json.loads(answer_text)
        except:
            pred_status = None
        if pred_status:
            if tap<=0.05:
                print(f"\n[Content Validation]")
                print(f"  Expected: {solution_gt}")
                print(f"  Predicted: {pred_status}")
            answer_score = compare_gt_pred(solution_gt, pred_status)
            
            # if pred_status == gt_status:
            #     answer_score = 2
            #     print("  Content validation: FULL MATCH")
            # else:
            #     answer_score = -1.5
            #     print("  Content validation: MISMATCH")
        else:
            answer_score = -1.5
            if tap<=0.05:
                print( "Fail to parse answer")
    else:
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