import argparse
import re

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import pandas as pd
import io
import ray
import os
import time
import threading
import socket

if __name__ == "__main__":
    ray.init(address='auto')
    num_nodes = os.environ['ARNOLD_WORKER_NUM']
    while True:
        current_nodes = ray.nodes()
        current_node_count = len(current_nodes)
        if current_node_count >= int(num_nodes)+1:
            break
    
    parser = argparse.ArgumentParser()

    parser.add_argument("--port", type=int, default=5000, help="Port number for the server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="IP for the server")
    args = parser.parse_args()

    @ray.remote(num_cpus=1, scheduling_strategy="SPREAD")
    def start_fastapi_server():

        def run_server():
            from single_sql_run import SqlRunner
            import socket

            def get_score(request, sql_runner):
                fix_table_name = request.get('fix_table_name',None)
                table_name = request.get('table_name',None)
                time_info = request.get('time_info',None)
                gt_df = request.get('gt_df',None)
                pred = request.get('pred',None)
                try:
                    gt_df = pd.read_csv(io.StringIO(gt_df))
                    pred_df = sql_runner(pred,table_name,fix_table_name,excute_time=time_info)
                    # print(pred_df)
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

            
            hostname = socket.gethostname()
            app = FastAPI()

            sql_runner = SqlRunner()

            @app.post("/get_reward")
            async def get_reward(request: Request):
                data = await request.json()
                reward = get_score(data, sql_runner)
                result = {"reward": reward}
                return JSONResponse(result)
            print(f"Starting FastAPI server on node: {hostname}")
            uvicorn.run(app, host=args.host, port=args.port, log_level="info")

        server_thread = threading.Thread(target=run_server)
        server_thread.daemon = True
        server_thread.start()
        return f"FastAPI server started on {socket.gethostname()}"
    
    print('start server on node')
    futures = [start_fastapi_server.remote() for _ in range(int(num_nodes))]

    results = ray.get(futures)
    for result in results:
        print(result)

    while True:
        time.sleep(600)