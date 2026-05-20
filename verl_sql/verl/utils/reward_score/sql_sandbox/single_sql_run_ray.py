from sqlalchemy import create_engine, text
import datetime
import time
import io
from tqdm import tqdm
import re
import pandas as pd
import requests
import ray
import mysql.connector

# 定义替换函数
def replace_func_2(match):
    # 提取匹配到的内容
    content = match.group(1)
    return f"`{content}`"

def address_AGG_2(input_str):
    return re.sub(r"AGG\(`([^`]+)`\)", replace_func_2, input_str)

# 定义替换函数
def replace_func(match):
    # 提取匹配到的内容
    content = match.group(1)
    return f"{content}"

def address_AGG(input_str):
    return re.sub(r"AGG\(`([^`]+)`\)", replace_func, input_str)

def address_AGG_3(input_str):
    return re.sub(r"AGG\(([^\(]+)\)", replace_func, input_str)

func_sql="""DELIMITER //

CREATE FUNCTION DATE_TRUNC(unit VARCHAR(20), dt DATETIME)
RETURNS DATETIME
DETERMINISTIC
BEGIN
    DECLARE result DATETIME;

    -- 根据不同的时间单位进行处理
    CASE LOWER(unit)
        -- 截断到年
        WHEN 'year' THEN
            SET result = DATE_FORMAT(dt, '%Y-01-01 00:00:00');
        -- 截断到季度
        WHEN 'quarter' THEN
            SET result = CONCAT(
                YEAR(dt),
                '-',
                LPAD((QUARTER(dt) - 1) * 3 + 1, 2, '0'),
                '-01 00:00:00'
            );
        -- 截断到月
        WHEN 'month' THEN
            SET result = DATE_FORMAT(dt, '%Y-%m-01 00:00:00');
        -- 截断到周
        WHEN 'week' THEN
            SET result = DATE_SUB(dt, INTERVAL WEEKDAY(dt) DAY);
            SET result = DATE_FORMAT(result, '%Y-%m-%d 00:00:00');
        -- 截断到日
        WHEN 'day' THEN
            SET result = DATE_FORMAT(dt, '%Y-%m-%d 00:00:00');
        -- 截断到小时
        WHEN 'hour' THEN
            SET result = DATE_FORMAT(dt, '%Y-%m-%d %H:00:00');
        -- 截断到分钟
        WHEN 'minute' THEN
            SET result = DATE_FORMAT(dt, '%Y-%m-%d %H:%i:00');
        -- 截断到秒
        WHEN 'second' THEN
            SET result = DATE_FORMAT(dt, '%Y-%m-%d %H:%i:%s');
        ELSE
            -- 不支持的时间单位，返回 NULL
            SET result = NULL;
    END CASE;

    RETURN result;
END //

DELIMITER ;
"""

from decimal import Decimal
def date2string(df):
    for line in df:
        for idx, ele in enumerate(line):
            if isinstance(ele, datetime.date):
                line[idx] = str(ele)
            elif isinstance(ele, Decimal):
                line[idx] = float(ele)
    return df

class SqlRunner:
    def __init__(self, db_user='root', db_password=None, db_host='localhost', db_port='3306', db_name='test_db'):
        self.db_user = db_user
        self.db_host = db_host
        self.db_port = db_port
        self.db_name = db_name
        self.timestamp='default()'

    def __call__(self, sql, table_name, fix_table_name, excute_time=None):
        ## 执行时间设置
        sql = sql.replace(table_name,fix_table_name)
        if excute_time is not None and excute_time!='NULL':
            datetime_str = f'{excute_time} 12:00:00'
            # 将日期时间字符串转换为 Unix 时间戳
            dt_obj = datetime.datetime.strptime(datetime_str, '%Y-%m-%d %H:%M:%S')
            timestamp = int(dt_obj.timestamp())
        else:
            timestamp = self.timestamp
        set_sql = f"set timestamp={timestamp};"
        def get_connection_config():
            return {
                'user': self.db_user,
                'host': self.db_host,
                'port': self.db_port,
                'database': self.db_name,
                'unix_socket': "/var/run/mysqld/mysqld.sock",
                'init_command': set_sql,
                'sql_mode': "STRICT_TRANS_TABLES,NO_ZERO_IN_DATE,NO_ZERO_DATE,ERROR_FOR_DIVISION_BY_ZERO,NO_ENGINE_SUBSTITUTION"
            }

        def create_connection():
            connection_config = get_connection_config()
            return mysql.connector.connect(**connection_config)
        try:
            sql_query = address_AGG_2(sql).replace('toDate','Date')
            answer_df = ray.data.read_sql(sql_query, create_connection).to_pandas()
            return answer_df
        except Exception as e:
            print(e)
            return None

    def get_score(self, g_df,p_df, allow_permute=True,allow_g_subset_of_p_row=False,allow_p_subset_of_g_row=False,allow_g_subset_of_p_col=True,allow_p_subset_of_g_col=False,strict_order=None):
        appSecret="LmGX7MqQe4i4I9vb0L4MMZn8"
        response = requests.post(url="https://data.bytedance.net/evals/api/v2/token/jwtToken", headers={
        }, json={
            "appId": "9oPrhSCOoME8",
            "appSecret": appSecret
        })
        g_df = g_df.fillna('*').replace([float('inf'), float('-inf')], 0)
        p_df = p_df.fillna('*').replace([float('inf'), float('-inf')], 0)
        g_df = date2string(g_df.to_numpy().tolist())
        p_df = date2string(p_df.to_numpy().tolist())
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

if __name__=='__main__':
    sql_runner = SqlRunner()
    sql = """SELECT
                env,
                results,
                COUNT(*) AS feedback_count,
                COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY env) AS ratio
            FROM
                dataset
            WHERE
                results IN ('like', 'dislike')
            GROUP BY
                env, results
            ORDER BY
                env DESC, results DESC
                """
    df = """request_id,env,query_type,query_content,answer_type,results,tags,content,查询时间,查询日期,id,created_at,用户数,对话数
21,stage,type1,最近30天的销售额走势图，按品类分组,ask,like,tag1,content1,2025-02-24 12:00:00,2025-02-24,101,1677206400,10,5
32,stage,type2,最近七天的销售额,ask,dislike,tag2,content2,2025-02-23 12:00:00,2025-02-23,102,1677120000,15,8
43,prod,type3,小米旗舰店的销量如何,ask,like,tag3,content3,2025-02-22 12:00:00,2025-02-22,103,1677033600,20,10
54,prod,type4,帮我看下团队人日均OnCall数，趋势如何？,ask,dislike,tag4,content4,2025-02-21 12:00:00,2025-02-21,104,1676947200,25,12
65,stage,type5,在表格中列出最近一周来每天的销售额,ask,like,tag5,content5,2025-02-20 12:00:00,2025-02-20,105,1676860800,30,15
76,prod,type6,好的谢谢,ask,dislike,tag6,content6,2025-02-19 12:00:00,2025-02-19,106,1676774400,35,18
87,stage,type7,继续,ask,like,tag7,content7,2025-02-18 12:00:00,2025-02-18,107,1676688000,40,20
98,prod,type8,asdsa,ask,dislike,tag8,content8,2025-02-17 12:00:00,2025-02-17,108,1676601600,45,25
109,stage,type9,最近七天的销售额,ask,like,tag9,content9,2025-02-16 12:00:00,2025-02-16,109,1676515200,50,30
1110,prod,type10,最近30天的销售额走势图，按品类分组,ask,dislike,tag10,content10,2025-02-15 12:00:00,2025-02-15,110,1676428800,55,35
1211,stage,type11,帮我看下团队人日均OnCall数，趋势如何？,ask,like,tag11,content11,2025-02-14 12:00:00,2025-02-14,111,1676342400,60,40
1312,prod,type12,在表格中列出最近一周来每天的销售额,ask,dislike,tag12,content12,2025-02-13 12:00:00,2025-02-13,112,1676256000,65,45
1413,stage,type13,小米旗舰店的销量如何,ask,like,tag13,content13,2025-02-12 12:00:00,2025-02-12,113,1676169600,70,50
1514,prod,type14,继续,ask,dislike,tag14,content14,2025-02-11 12:00:00,2025-02-11,114,1676083200,75,55
1615,stage,type15,好的谢谢,ask,like,tag15,content15,2025-02-10 12:00:00,2025-02-10,115,1675996800,80,60
1716,prod,type16,asdsa,ask,dislike,tag16,content16,2025-02-09 12:00:00,2025-02-09,116,1675910400,85,65
1817,stage,type17,最近七天的销售额,ask,like,tag17,content17,2025-02-08 12:00:00,2025-02-08,117,1675824000,90,70
1918,prod,type18,最近30天的销售额走势图，按品类分组,ask,dislike,tag18,content18,2025-02-07 12:00:00,2025-02-07,118,1675737600,95,75
2019,stage,type19,帮我看下团队人日均OnCall数，趋势如何？,ask,like,tag19,content19,2025-02-06 12:00:00,2025-02-06,119,1675651200,100,80
2120,prod,type20,在表格中列出最近一周来每天的销售额,ask,dislike,tag20,content20,2025-02-05 12:00:00,2025-02-05,120,1675564800,105,85
"""
    config = dict(db_user='root', db_password=None, db_host='localhost', db_port='3306', db_name='test_db')
    # engine = create_engine(f"mysql+mysqlconnector://{config['db_user']}@{config['db_host']}:{config['db_port']}/{config['db_name']}?unix_socket=/var/run/mysqld/mysqld.sock")
    fix_table_name = 'dataset'
    # df = pd.read_csv(io.StringIO(df))
    # df.to_sql(fix_table_name, con=engine, if_exists='replace', index=False)
    answer_df = sql_runner(sql, 'dataset', 'dataset', excute_time='2025-02-24')
    print(answer_df)
    print(sql_runner.get_score(answer_df, answer_df))

    # import mysql.connector

    # import ray
    # timestamp = 1677206400
    # set_sql =  f"set timestamp={timestamp};"
    # def create_connection():
    #     return mysql.connector.connect(
    #         user='root',
    #         host='localhost',
    #         connection_timeout=30,
    #         database="test_db",
    #         unix_socket="/var/run/mysqld/mysqld.sock",
    #         init_command=set_sql,
    #         sql_mode = "STRICT_TRANS_TABLES,NO_ZERO_IN_DATE,NO_ZERO_DATE,ERROR_FOR_DIVISION_BY_ZERO,NO_ENGINE_SUBSTITUTION"
    #     )

    # sql = 'select current_date from MY_SPECIAL_TABLE'

    # # Get all movies
    # # ray.data.read_sql(set_sql,create_connection)
    # dataset = ray.data.read_sql(sql, create_connection)
    # # Get movies after the year 1980
    # print(dataset.to_pandas())