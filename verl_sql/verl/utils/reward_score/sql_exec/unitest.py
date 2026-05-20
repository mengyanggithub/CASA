import traceback
import requests
import json
from traceback import print_exc
import requests
import pandas as pd
import time
import re
from .code_executor import SQLExecutor,PythonExecutor

def alias_modify(code, df):
    # 定义正则表达式模式，用于匹配代码中所有被单引号包围的字符串
    pattern = r"'(.*?)'"
    # 在代码字符串中查找所有匹配模式的子字符串
    matches = re.findall(pattern, code)
    # 将数据框中所有出现在匹配列表中的值替换为 -1
    new_df = df.replace(matches, -1)
    # 返回替换后的新数据框
    return new_df


def modify_code(code,base_time,exec_type):
    def get_time_info(date_string):
        # 正则表达式提取年、月、日
        match = re.match(r"(\d{4})-(\d{1,2})-(\d{1,2})", date_string)

        if match:
            year, month, day = match.groups()
            
            # 将提取的年、月、日转换为整数，如果有前导零，整数转换会自动去掉
            year = int(year)
            month = int(month)
            day = int(day)
            
            return True,(year,month,day)
        else:
            return False,None
    if exec_type=="sql":
        code=code.replace("CURRENT_DATE",f"'{base_time}'").replace("current_date",f"'{base_time}'")
    elif exec_type=="python":
        is_success,time_info=get_time_info(base_time)
        code=code.replace("now()",f"get({time_info[0]}, {time_info[1]}, {time_info[2]})")

    return code


def get_score(g_code,p_code,g_df,p_df,allow_permute=True,allow_g_subset_of_p_row=False,allow_p_subset_of_g_row=False,allow_g_subset_of_p_col=True,allow_p_subset_of_g_col=False,strict_order=None):
    appSecret="LmGX7MqQe4i4I9vb0L4MMZn8"
    response = requests.post(url="https://data.bytedance.net/evals/api/v2/token/jwtToken", headers={
    }, json={
        "appId": "9oPrhSCOoME8",
        "appSecret": appSecret
    })

    token = response.json()['accessToken']['token']
    params = {
        "g_df": g_df,
        "p_df": p_df,
    }
    user_id = "yangmeng.89" # 需要替换成真实用户的邮箱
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
    )
    return response.json()["data"]["score"]

def partial_score_func(gt_df,pred_df):
    return -1.0
    # def convert_int_to_float(df):
    #     for col in df.columns:
    #         if pd.api.types.is_integer_dtype(df[col]):
    #             df[col] = df[col].astype(float)
    #     return df
    # gt_df = convert_int_to_float(gt_df)
    # pred_df=convert_int_to_float(pred_df)
    # if len(gt_df) == len(pred_df):
    #     common_columns = []
    #     for colA in gt_df.columns:
    #         for colB in pred_df.columns:
    #             if gt_df[colA].equals(pred_df[colB]):
    #                 common_columns.append((colA, colB))
    #         return 0.8
    #     else:
    #         return -1.0
    # else:
    #     return -1.0

def get_unittest_reward(dataset_id,gt_code,pred_code,gt_type="sql",pred_type="sql",igore1000=True,alias_check=True):
    try:
        if gt_type=="sql":
            gt_executor=SQLExecutor()
        else:
            gt_executor=PythonExecutor()

        if pred_type=="sql":
            pred_executor=SQLExecutor()
        else:
            pred_executor=PythonExecutor()

        is_gt_success,gt_df=gt_executor.execute(code=gt_code,dataSetId=dataset_id)
        is_pred_success,pred_df=pred_executor.execute(code=pred_code,dataSetId=dataset_id)
        gt_df_tmp=gt_df
        pred_df_tmp=pred_df

        #GT错误，此条数据无效
        if is_gt_success==False:
            return "GT错误，此条数据无效",0.0,None,None
        #pred执行报错
        elif is_pred_success==False:
            return "pred执行报错",-1.0,None,None
        #打分策略 https://bytedance.larkoffice.com/docx/CJPOdAs2VoeoJXxXxMQcjdrTnvm?chat_type=single&lang=zh&message_type=text
        else:
            gt_df = gt_df.fillna(0).replace([float('inf'), float('-inf')], 0)
            pred_df = pred_df.fillna(0).replace([float('inf'), float('-inf')], 0)
            print(gt_df)
            print(pred_df)

            partial_score=partial_score_func(gt_df,pred_df)

            if alias_check:
                gt_df_modify=alias_modify(gt_code,gt_df)
                pred_df_modify=alias_modify(pred_code,pred_df)
            gt_df=gt_df.to_numpy().tolist()
            pred_df=pred_df.to_numpy().tolist()
            score=get_score(g_code=None,p_code=None,g_df=gt_df,p_df=pred_df)
            if score==1:
                return "有值，且非零，绝对正确",1.0,gt_df_tmp,pred_df_tmp
            elif score==0:
                if igore1000 and len(gt_df)>=1000 and len(pred_df)>=1000:
                    return "有值，且非零，gt和pred都大于1000行，忽略",max(0.0,partial_score),gt_df_tmp,pred_df_tmp
                elif alias_check:
                    gt_df = gt_df_modify.fillna(0).replace([float('inf'), float('-inf')], 0)
                    pred_df = pred_df_modify.fillna(0).replace([float('inf'), float('-inf')], 0)
                    gt_df=gt_df.to_numpy().tolist()
                    pred_df=pred_df.to_numpy().tolist()
                    score=get_score(g_code=None,p_code=None,g_df=gt_df,p_df=pred_df)
                    return "有值，且非零，别名导致失败，非绝对正确",max(1.0 if score==1 else -1.0,partial_score) ,gt_df_tmp,pred_df_tmp
                return "有值，且非零，绝对错误",max(-1.0,partial_score),gt_df_tmp,pred_df_tmp
            elif score==-2:
                return "有值，为零值，绝对错误",max(-1.0,partial_score),gt_df_tmp,pred_df_tmp
            elif score==-3:
                return "无法执行，绝对错误",max(-1.0,partial_score),gt_df_tmp,pred_df_tmp
            elif score==-4:
                return "pred空值，绝对错误",max(-1.0,partial_score),gt_df_tmp,pred_df_tmp
            elif score==-1:
                return "有值，且非零，GT code有误",0.0,gt_df_tmp,pred_df_tmp
            elif score==-5:
                return "GT code有误",0.0,gt_df_tmp,pred_df_tmp
            elif score==-6:
                return "空值",0.0,gt_df_tmp,pred_df_tmp
            else:
                return "规范外case",0.0,gt_df_tmp,pred_df_tmp
    except:
        print_exc()
        return "链路报错",0.0,None,None

if __name__=="__main__":
    dataset_id=3531855
    gt_code='''```python
# 获取每个商家的产品利润最高的产品名称
sql = f"""
SELECT `商家名称`, `产品名称`, sum(`利润`) as `产品利润`
FROM `dataset`
WHERE `商家名称` LIKE '%常%'
GROUP BY `商家名称`
ORDER BY `产品利润` DESC
LIMIT 1
"""

# 执行SQL查询获取数据
df = execute_sql(sql)

# 打印商家名称包含常的每个商家的产品利润最高的产品名称
answer(df)
```
'''
    gt_type="python"

    pred_code='''WITH MaxProfitProduct AS (
    SELECT 
        `商家id`,
        `产品名称`,
        `利润`,
        ROW_NUMBER() OVER (PARTITION BY `商家id` ORDER BY `利润` DESC) AS rank
    FROM 
        dataset
    WHERE 
        `商家名称` LIKE '%常%'
)
SELECT 
    `商家id`,
    `产品名称`,
    `利润`
FROM 
    MaxProfitProduct
WHERE 
    rank = 1
'''

    pred_type="sql"
    # msg,score=get_unittest_reward(dataset_id,gt_code,pred_code,gt_type=gt_type,pred_type=pred_type)
    msg = get_unittest_reward(dataset_id,gt_code,pred_code,gt_type=gt_type,pred_type=pred_type)
    print(msg)
    print(0)