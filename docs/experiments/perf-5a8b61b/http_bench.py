import time,threading,asyncio,json,socket,tempfile
from pathlib import Path
import httpx,uvicorn
from aegis_agent.service import create_app
from scripts.experiments.concurrency_gradient import FakeAgent,_latency_summary
async def test(port):
 rows=[]
 for rep in range(3):
  for n in [[10,25,50],[50,10,25],[25,50,10]][rep]:
   async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{port}',trust_env=False,timeout=15) as client:
    async def post(i):
     start=time.perf_counter()
     r=await client.post('/runs',json={'input':str(i),'idempotency_key':f'{rep}-{n}-{i}'})
     assert r.status_code==202,r.text
     return r.json()['id'],(time.perf_counter()-start)*1000
    begin=time.perf_counter()
    batch=await asyncio.gather(*(post(i) for i in range(n)))
    elapsed=time.perf_counter()-begin
    ids=[x[0] for x in batch]
    assert len(set(ids))==n
    async def verify(run):
     for _ in range(100):
      r=await client.get('/runs/'+run)
      r.raise_for_status()
      if r.json()['status']=='succeeded':return True
      await asyncio.sleep(.02)
     raise RuntimeError(run)
    ok=await asyncio.gather(*(verify(i) for i in ids))
    rows.append(dict(n=n,rep=rep+1,post_qps=n/elapsed,post_ms=_latency_summary([x[1] for x in batch]),ok=sum(ok)))
    Path('../perf-5a8b61b/http.json').write_text(json.dumps(rows,indent=2))
with tempfile.TemporaryDirectory() as tmp,socket.socket() as sock:
 sock.bind(('127.0.0.1',0))
 app=create_app(Path(tmp)/'db.sqlite',runner=FakeAgent(42),max_workers=8,max_active_runs=500,max_queued_runs=2000)
 server=uvicorn.Server(uvicorn.Config(app,log_level='error',access_log=False))
 thread=threading.Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True)
 thread.start()
 try:
  for _ in range(200):
   if server.started: break
   time.sleep(.02)
  asyncio.run(test(sock.getsockname()[1]))
 finally:
  server.should_exit=True
  thread.join(10)
