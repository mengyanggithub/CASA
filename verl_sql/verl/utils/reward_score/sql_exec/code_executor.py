from abc import ABC, abstractmethod
import pandas as pd
import json
import requests
import time
import re
from traceback import print_exc

class Executor(ABC):
    @abstractmethod
    def execute(self, code: str = "", dataSetId: int = None):
        pass
    def request_wrapper(self,url, headers, payload, code_retry: bool = False, retry: int = 3):
        res_body = {}
        while retry:
            response = requests.post(url, headers=headers, json=payload)
            if response.status_code >= 300:  # aeolus service error, direct return
                time.sleep(5)
                retry -= 1
                if not retry:
                    raise Exception(f'Aeolus service returns code {response.status_code}')
                continue
            res = json.loads(response.text)
            if code_retry:
                if res.get('code') != 'llm/ok':
                    time.sleep(5)
                    retry -= 1
                    msg = res.get('msg').encode().decode('unicode-escape')
                    if not retry:
                        raise Exception(f'Aeolus service returns msg {msg}')
                    continue
            else:
                if res.get('code') != 'llm/ok':
                    msg = res.get('msg').encode().decode('unicode-escape')
                    raise Exception(f"Aeolus service returns msg {msg}")
            res_body = res
            
            break
        return res_body 

class SQLExecutor(Executor):
    def execute(self, code: str = "", dataSetId: int = None):
        try:
            df, resp, error = self.aeolus_get_df_ansisql_chatbi_v2(ansiSql=code,dataSetId=dataSetId)
            if error=="":
                return True,df
            return False,df
        except Exception as e:
            print_exc()
            return False,None
        
    def aeolus_get_df_ansisql_chatbi_v2(self, ansiSql: str = "", dataSetId: int = None,
                                    sqlCalibrateEnable: str = "true") -> object:
        assert dataSetId is not None
        url = "https://data.bytedance.net/aeolus/llm/openApi/v2/chatbi/executeSql"
        data = {
            "dataSetId": dataSetId,
            "emailPrefix": "hezhongwei",
            "sql": ansiSql,
            "sqlCalibrateEnable": sqlCalibrateEnable
        }
        headers = {
            'x-from': 'Evals',
            'x-token': '0xn0zk6gabtec3grsrdpdrjde8ifwphg',
            'x-user': 'hezhongwei',
            'Content-Type': 'application/json',
            #'Cookie': 'locale=en-us; session=eyJhZW9sdXNfdjFfbG9naW4iOiJoZXpob25nd2VpIn0.ZTPDUQ.Wq9ywtfHBz7Z5Qpt1cP-UmcETRE; locale=en-us; session=eyJhZW9sdXNfdjFfbG9naW4iOiJoZXpob25nd2VpIn0.ZTPEIw.Gp1dc9D1NzyXGJguknFTWA33Rms; locale=en-us; session=eyJhZW9sdXNfdjFfbG9naW4iOiJoZXpob25nd2VpIn0.ZTVgYA.QSVB9u3s1KH9Qcxsd9CpgjiDQ3Y'
        }
        resp = self.request_wrapper(url, headers, data)
        # resp = response.json()
        error = ""
        try:
            data = resp["data"]
            rows = data["rowList"]
            # TODO: 现在都按照string返回，不涉及dtype
            df = pd.DataFrame(rows, )
        except Exception as e:
            df = None
            error = str(e)
        return df, resp, error
    
class PythonExecutor(Executor):
    def execute(self, code: str = "", dataSetId: int = None):
        url = "https://data.bytedance.net/aeolus/llm/openApi/v2/ada/execute"
        code = self.extract_python_code(code)[-1]
        payload = json.dumps({
            "scene": "dataset",
            "dataSetId": int(dataSetId),
            "code": code
        })
        headers = {
            'x-token': '3fbe501e62784c91a71aa65834f7f56b',
            'x-user': 'hezhongwei',
            'Content-Type': 'application/json',
            'Cookie': 'session=eyJhZW9sdXNfdjFfbG9naW4iOiJoZXpob25nd2VpIn0.ZnF85A.jCCJRFIO8Chz0sFKsTWwVXK6E_8; session=eyJhZW9sdXNfdjFfbG9naW4iOiJoZXpob25nd2VpIn0.ZnwnTg.JDKFtMdTRHNaWHwx15ILNICjy-E'
        }
        
        response = requests.request("POST", url, headers=headers, data=payload)
        try:
            df = json.loads(response.text)["data"]["renderResult"]["datasets"]
            df = pd.DataFrame.from_dict(df)
            return True,df
        except:
            print(response.text)
            return False,None
    def extract_python_code(self,input_string):
        # 使用正则表达式匹配Python代码块
        code_blocks = re.findall(r'```python(.*?)```', input_string, re.DOTALL)
        if len(code_blocks) == 0:
            code_blocks = re.findall(r'<code>(.*?)</code>', input_string, re.DOTALL)
        if len(code_blocks) == 0:
            return [input_string]
        else:
            return code_blocks

if __name__=="__main__":
    sql_executor = SQLExecutor()
    dataSetId = 1929894
    code="""
SELECT p_date, AGG(`日均本地推竞价广告消耗`)
FROM your_table_name
WHERE p_date >= CURDATE() - INTERVAL 2 DAY;"""
    
    is_success,df=sql_executor.execute(code=code,dataSetId=dataSetId)
    print(df)
    # python_executor=PythonExecutor()
#     code='''
# import arrow
# # 获取最近7天的日期范围
# end_date = arrow.now().floor('day')
# start_date = end_date.shift(days=-7)
# # 获取最近7天SQL查询的DAU
# sql = f"""
# SELECT `p_date`,sum(`DAU`) as `total_dau`
# FROM `数据集`
# WHERE `p_date` >= '{start_date.strftime("%Y-%m-%d")}' AND `p_date` < '{end_date.strftime("%Y-%m-%d")}'
# """
# df = execute_sql(sql)
# # 打印最近7天SQL查询的DAU
# answer(df)
# '''
#     code="""首先，我们需要确定昨天的日期范围。
# 然后，我们需要从`table_name`表中获取数据，计算昨天的销售额和订单量。
# 其中，通过计算字段`销售额` 得出销售额`，字段`数量` 得出订单量。
# 最后，我们需要计算周环比，即利用当天的销售额减去上周的销售额，再除以上周的销售额来获得周环比。
# [ACTION]: python_code_sandbox
# [ACTION INPUT]:
# ```python
# import arrow
# # 获取昨天的日期范围
# yesterday = arrow.now().shift(days=-1)
# # 获取昨天的销售额和订单量
# sql = f\"\"\"
# select sum(`销售额`) as `销售额`, sum(`数量`) as `订单量`
# from table_name
# where `订单日期` = '{yesterday.strftime(\"%y-%m-%d\")}'
# \"\"\"
# df = execute_sql(sql)
# # 获取前一期的销售额和订单量
# sql_previous = f\"\"\"
# select sum(`销售额`) as `销售额`, sum(`数量`) as `订单量`
# from table_name
# where `订单日期` = '{yesterday.shift(weeks=-1).strftime(\"%y-%m-%d\")}'
# \"\"\"
# df_previous = execute_sql(sql_previous)
# # 计算周环比
# df['销售额周环比'] = (df['销售额'] - df_previous['销售额']) / df_previous['销售额']
# df['订单数周环比'] = (df['订单量'] - df_previous['订单量']) / df_previous['订单量']
# # 打印昨天销售额和订单量的周环比
# answer(df)
# ```
# """
#     is_success,df=python_executor.execute(code=code,dataSetId=dataSetId)
#     print(df,is_success)