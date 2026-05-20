import re
from typing import Dict, Tuple, Optional
import json
import random
import os
import pandas as pd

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
        if answer_text=='':
            answer = []
        else:
            s = answer_text.split('|')
            answer = []
            for ele in s:
                answer.append(int(ele.strip()))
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
    return answer, processed_str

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
        'think_end': ('</think>', 1)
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
        print("  [Error] Incorrect tag order: Expected <think>...</think>")
        validation_passed = False
        return validation_passed
    else:
        print("  Tag sequence validation passed")

    return validation_passed

def get_f1_score(gt, ans):
    """Computes F1 score for a given ground truth and predicted answer.

    Args:
        gt: Ground truth answer
        ans: Predicted answer

    Returns:
        F1 score
    """
    gt_set = set(gt)
    ans_set = set(ans)

    # Compute precision, recall, and F1 score
    precision = len(gt_set.intersection(ans_set)) / len(ans_set) if len(ans_set) > 0 else 0
    recall = len(gt_set.intersection(ans_set)) / len(gt_set) if len(gt_set) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return f1_score
    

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
    answer, processed_str = extract_solution(solution_str)
    
    if tap<=0.05:
        print(f"[Model Answer] Extracted text: {answer}")
        print(f"\n[Model Response]\n{processed_str}")

    format_score = -format_reward if answer is None else format_reward

    if answer is None:
        print(f'[Error] Failed to extract answer from model response: {processed_str}')

    # Validate answer content
    answer_score = 0

    if answer:
        if tap<=0.05:
            print(f"\n[Content Validation]")
            print(f"  Expected: {solution_gt['ans']}")
            print(f"  Predicted: {answer}")

        gt = solution_gt['ans']
        prev = []
        for i in answer:
            if i not in prev:
                prev.append(i)
            else:
                answer_score -= 0.2
        f1_score = get_f1_score(gt, answer)
        answer_score += 2*f1_score

    total_score = format_score + answer_score
    if tap<0.05:
        print("\n" + "-"*80)
        print(f" Final Score ".center(80, '-'))
        print(f"  Format: {format_score}")
        print(f"  Answer: {answer_score}")
        print(f"  Total: {total_score}")
        print("="*80 + "\n")

    return {'score': total_score, 'acc': answer_score}