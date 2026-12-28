from scripts.experiments import concurrency_gradient as c
import time,json
from pathlib import Path
from datetime import datetime
out=Path('../perf-5a8b61b/queued.json')
rows=[]
for rep in range(3):
 for n in [100,200,500]:
  for w in [[4,8,16,32],[32,16,8,4],[16,4,32,8]][rep]:
   agent=c.FakeAgent(20261228)
   with __import__('tempfile').TemporaryDirectory() as tmp, c.ExecutionService(Path(tmp)/'runs.db',runner=agent,max_workers=w,max_active_runs=500,max_queued_runs=2000) as svc:

    start=time.process_time()
    b=c._run_batch(svc,concurrency=n,key_fn=lambda i:f'bench-{i}',payload={'input':'hello'},sampling_interval_seconds=.02)
    cpu=time.process_time()-start
    d=c._summarize_batch(b['raw'],expected_submissions=n,side_effects=agent.side_effects,total_end=b['total_end'],resources=b['resources'],service=svc)
    q=[(datetime.fromisoformat(r.started_at)-datetime.fromisoformat(r.created_at)).total_seconds()*1000 for r in svc.store.list_runs() if r.started_at]
    rows.append(dict(rep=rep+1,workers=w,n=n,queue_ms=c._latency_summary(q),cpu_s=cpu,**d))
    out.write_text(json.dumps(rows,indent=2))
    print(rep,n,w,d['succeeded'],d['errors'],flush=True)
