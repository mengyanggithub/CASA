from sqlalchemy import create_engine, text
import datetime
import time
import io
from tqdm import tqdm
import re
import pandas as pd
import requests
import ray
import os
import subprocess

@ray.remote(num_cpus=1, scheduling_strategy="SPREAD")
def create_table(input_files):
    subprocess.Popen(['sudo', 'mysqld_safe', '--skip-grant-tables'],
                         stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL,
                         start_new_session=True)
        # 等待 MySQL 服务启动，可根据实际情况调整等待时间
    time.sleep(5)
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
        # 检查数据库是否存在
        try:
            conn.execute(text(func_sql))
        except Exception as e:
            print(e)

    engine = create_engine(f"mysql+mysqlconnector://{config['db_user']}@{config['db_host']}:{config['db_port']}/{config['db_name']}?unix_socket=/var/run/mysqld/mysqld.sock")
    for fs in input_files:
        t = pd.read_parquet(fs)
        print(fs)
        for _, line in t.iterrows():
            # print(line)
            fix_table_name = line['fix_table_name']
            df = pd.read_csv(io.StringIO(line['dataframe']))
            df.to_sql(fix_table_name, con=engine, if_exists='replace', index=False)

    return 'success'

if __name__ == '__main__':
    ray.init(address='auto')
    num_nodes = os.environ['ARNOLD_WORKER_NUM']
    while True:
        current_nodes = ray.nodes()
        current_node_count = len(current_nodes)
        if current_node_count >= int(num_nodes)+1:
            break
    ## 写一个args写入函数，方便从外部传入train_files和test_files
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_files', type=str, required=True, default='')                                                                               
    parser.add_argument('--test_files', type=str, default='')

    args = parser.parse_args()

    input_files = eval(args.train_files)
    if args.test_files != '':
        input_files.extend(eval(args.test_files))

    results = [create_table.remote(input_files) for _ in range(int(num_nodes))]
    final_result = ray.get(results)
    ray.shutdown()                                                                                       