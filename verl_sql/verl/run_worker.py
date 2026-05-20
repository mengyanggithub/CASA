import time
from ray.dashboard.modules.job.common import JobStatus
from ray.job_submission import JobSubmissionClient
client = JobSubmissionClient("http://master_node:8265")
job = client.list_jobs()
while len(job)==0:
    time.sleep(60)
    job = client.list_jobs()
print("get 1 job")

while (len(job)>0 and  job[0].status==JobStatus.RUNNING):
    time.sleep(60)
    job = client.list_jobs()