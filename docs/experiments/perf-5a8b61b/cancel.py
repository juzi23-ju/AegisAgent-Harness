import time,threading,tempfile,json
from pathlib import Path
from aegis_agent.service import ExecutionService,RunCancelled
from scripts.experiments.concurrency_gradient import _latency_summary
calls=[]
started=threading.Event()
def runner(x,token):
 calls.append(x)
 if x=='error': raise ValueError('deliberate error')
 if x=='ok': return 'ok'
 started.set()
 deadline=time.monotonic()+4
 while not token.cancelled and time.monotonic()<deadline: time.sleep(.005)
 if token.cancelled: raise RunCancelled(token.reason or 'cancelled')
 raise TimeoutError()
rows={k:[] for k in ['queued','running','next_after_error']}
with tempfile.TemporaryDirectory() as tmp,ExecutionService(Path(tmp)/'db',runner=runner,max_workers=1,max_active_runs=10,max_queued_runs=100) as s:
 for i in range(50):
  started.clear()
  a=s.submit('running')
  assert started.wait(2)
  b=s.submit('queued')
  for key,r in [('queued',b),('running',a)]:
   t=time.perf_counter()
   assert s.cancel(r.id,wait_timeout=2).status.value=='cancelled'
   rows[key].append((time.perf_counter()-t)*1000)
  assert s.wait_for_terminal(s.submit('error').id,timeout=2).status.value=='failed'
  t=time.perf_counter()
  assert s.wait_for_terminal(s.submit('ok').id,timeout=2).status.value=='succeeded'
  rows['next_after_error'].append((time.perf_counter()-t)*1000)
assert 'queued' not in calls and len(calls)==150
print({k:_latency_summary(v) for k,v in rows.items()})
Path('../perf-5a8b61b/cancel.json').write_text(json.dumps(rows,indent=2))
