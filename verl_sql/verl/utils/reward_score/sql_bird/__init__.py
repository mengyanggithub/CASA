import re
from typing import Dict, Tuple, Optional
from func_timeout import func_timeout, FunctionTimedOut
import sqlite3
from traceback import print_exc
import random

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

def extract_solution(solution_str: str,extra_info) -> Tuple[Optional[str], str]:
    """Extracts the final answer from the model's response string.
    
    Args:
        solution_str: Raw response string from the language model
        
    Returns:
        Tuple containing (extracted_answer, processed_string)
    """
    # Split response to isolate assistant output
    # print(f"###############{solution_str}#####################")
    # if "<｜Assistant｜>" in solution_str:
    #     processed_str = solution_str.rsplit("<｜Assistant｜>", 1)[1]
    # elif "<|im_start|>assistant" in solution_str:
    #     processed_str = solution_str.rsplit("<|im_start|>assistant", 1)[1]
    # else:
    #     if solution_str.strip().startswith('<think>'):
    #         processed_str = solution_str.strip()
    #     else:
    #         print("[Error] Failed to locate model response header")
    #         return None, solution_str
    
    try:
        processed_str = solution_str
        #answer_text = processed_str.split('</think>')[1].strip()
        answer_text = extract_sql_from_markdown(processed_str)
    except:
        try:
            processed_str = solution_str
            #answer_text = processed_str.split('</think>')[1].strip()
            answer_text = extract_sql_from_markdown_2(processed_str)
        except:
            print(processed_str)
            print(extra_info)
            print("[Error] Failed to parse sql text")
            print_exc()
            return None, processed_str

    # Extract final answer using XML-style tags
    # answer_pattern = r'<answer>(.*?)</answer>'
    # matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))
    
    # if not matches:
    #     print("[Error] No valid answer tags found")
    #     return None, processed_str
        
    # final_answer = matches[-1].group(1).strip()
    return answer_text, processed_str

def execute_sql(predicted_sql,ground_truth, db_path):
    conn = None
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # 执行预测SQL
        cursor.execute(predicted_sql)
        predicted_res = set(cursor.fetchall())  # 直接转换为集合，避免中间列表
        
        # 执行真实SQL
        cursor.execute(ground_truth)
        ground_truth_res = set(cursor.fetchall())
        
        return 1.0 if predicted_res == ground_truth_res else 0.1
    except Exception as e:
        return 0.0
    finally:
        if conn:
            conn.close() 

def get_score(predicted_sql,ground_truth,meta_time_out=5.0):
    try:
        db_place=ground_truth.get("db_place",None)
        ground_truth_sql=ground_truth.get("gt_sql",None)
        res = func_timeout(meta_time_out, execute_sql,
                                  args=(predicted_sql, ground_truth_sql, db_place))
        return res
    except FunctionTimedOut:
        res = 0.0
        print_exc()
        return res
    except Exception as e:
        res = 0.0
        print_exc()
        return res


def compute_score(data_source, solution_str, ground_truth, extra_info):
    solution_gt=ground_truth

    # Extract model answer
    answer_text, processed_str = extract_solution(solution_str,extra_info)

    answer_score=get_score(answer_text,solution_gt)
    print({'index':extra_info["index"],'score': answer_score, 'acc': answer_score})
    
    return {'score': answer_score, 'acc': answer_score}


if __name__ == "__main__":
    db_root_path="/mnt/bn/sophon-exp-hl/exp/yangmeng/DAMO-ConvAI/bird/llm/data/dev_20240627/dev_databases/"
    db_name="california_schools"
    pred_str="<｜Assistant｜><think></think><sql>SELECT ROUND(MAX(`FRPM Count (K-12)` / `Enrollment (K-12)`), 2) FROM frpm WHERE `County Name` = 'Alameda';</sql>"
    gt={
        "db_place":db_root_path + db_name + '/' + db_name + '.sqlite',
        "gt_sql":"SELECT `Free Meal Count (K-12)` / `Enrollment (K-12)` FROM frpm WHERE `County Name` = 'Alameda' ORDER BY (CAST(`Free Meal Count (K-12)` AS REAL) / `Enrollment (K-12)`) DESC LIMIT 1"
    }
    extra_info={"train":1}
    a=compute_score(pred_str,gt,extra_info)

    pred_sql="""SELECT movie_title 
FROM movies
WHERE movie_release_year = 1945
ORDER BY movie_popularity DESC;
"""
    gt_sql="""SELECT movie_title FROM movies WHERE movie_release_year = 1945 ORDER BY movie_popularity DESC LIMIT 1"""
    path="/mnt/bn/sophon-exp-hl/exp/yangmeng/DAMO-ConvAI/bird/llm/data/dev_databases/train/train_databases/movie_platform/movie_platform.sqlite"

    score=execute_sql(pred_sql,gt_sql, path)
    print(0)