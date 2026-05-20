from sqlalchemy import create_engine, text
import datetime
import time
import io
from tqdm import tqdm
import re
import pandas as pd
import requests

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
config = dict(db_user='root', db_password=None, db_host='localhost', db_port='3306', db_name='test_db')

engine = create_engine(f"mysql+mysqlconnector://{config['db_user']}@{config['db_host']}:{config['db_port']}?unix_socket=/var/run/mysqld/mysqld.sock")
with engine.connect() as conn:
    # 检查数据库是否存在
    result = conn.execute(text(f"""SHOW DATABASES LIKE '{config["db_name"]}'"""))
    if result.fetchone() is None:
        # 如果数据库不存在，则创建它
        conn.execute(text(f"""CREATE DATABASE {config["db_name"]}"""))
        print(f"数据库 {config['db_name']} 已创建。")
    else:
        print(f"数据库 {config['db_name']} 已存在。")

engine = create_engine(f"mysql+mysqlconnector://{config['db_user']}@{config['db_host']}:{config['db_port']}/{config['db_name']}?unix_socket=/var/run/mysqld/mysqld.sock")
with engine.connect() as conn:
    try:
        conn.execute(text(func_sql))
    except Exception as e:
        print(e)

train_files = ['/mnt/bn/boxiao-test/lf_code/rl_train/long_cot/data/sql_unittest/train_text2sql_sb.parquet','/mnt/bn/boxiao-test/lf_code/rl_train/long_cot/data/sql_unittest/train_text2sql_sb_old_box.parquet','/mnt/bn/boxiao-test/lf_code/rl_train/long_cot/data/sql_unittest/train_text2sql_ym_medium_0305_filter_empty.parquet']
test_files = ['/mnt/bn/boxiao-test/lf_code/rl_train/long_cot/data/sql_unittest/test_text2sql_sb.parquet','/mnt/bn/boxiao-test/lf_code/rl_train/long_cot/data/sql_unittest/test_text2sql_ym_medium_0305_filter_empty.parquet']

d = []
for train_file in train_files:
    d.append(pd.read_parquet(train_file))
train_d = pd.concat(d,axis=0)

d = []
for test_file in test_files:
    d.append(pd.read_parquet(test_file))
test_d = pd.concat(d,axis=0)

for idx, line in train_d.iterrows():
    # print(line)
    engine = create_engine(f"mysql+mysqlconnector://{config['db_user']}@{config['db_host']}:{config['db_port']}/{config['db_name']}?unix_socket=/var/run/mysqld/mysqld.sock")
    fix_table_name = line['fix_table_name']
    df = pd.read_csv(io.StringIO(line['dataframe']))
    df.to_sql(fix_table_name, con=engine, if_exists='replace', index=False)

for idx, line in test_d.iterrows():
    engine = create_engine(f"mysql+mysqlconnector://{config['db_user']}@{config['db_host']}:{config['db_port']}/{config['db_name']}?unix_socket=/var/run/mysqld/mysqld.sock")
    fix_table_name = line['fix_table_name']
    df = pd.read_csv(io.StringIO(line['dataframe']))
    df.to_sql(fix_table_name, con=engine, if_exists='replace', index=False)


