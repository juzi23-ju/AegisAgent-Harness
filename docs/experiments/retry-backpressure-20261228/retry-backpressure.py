import asyncio, json, statistics, time, tempfile, threading, platform, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from aegis_agent.service.store import SQLiteRunStore
from aegis_agent.service import ExecutionService, RunLimitExceededError
from tests.test_retry_integration import attach_tool_info, make_dispatcher, tiny_policy, SIDE_EFFECT_READ_ONLY

def stats(xs):
    v=sorted(xs)
    def pct(p): return v[max(0,min(len(v)-1,__import__('math').ceil(p*len(v))-1))]
    return dict(n=len(v),p50_ms=round(statistics.median(v),4),p95_ms=round(pct(.95),4),p99_ms=round(pct(.99),4))
def measured(fn):
    t=time.perf_counter(); r=fn(); return r,(time.perf_counter()-t)*1000
async def retry_bench():
    rows=[]
    for failures in range(4):
        for rep in range(30):
            calls=[0]
            async def read(value="x"):
                calls[0]+=1
                if calls[0]<=failures: raise ConnectionError("injected pre-response reset")
                return "ok"
            attach_tool_info(read,"reader",side_effect=SIDE_EFFECT_READ_ONLY)
            dispatcher=make_dispatcher([read],policy=tiny_policy(2))
            t=time.perf_counter()
            result=await dispatcher.dispatch("reader",{"value":"x"},session_id="bench")
            elapsed=(time.perf_counter()-t)*1000
            ok=result=="ok"
            assert calls[0]==min(failures+1,3),(failures,calls)
            assert ok==(failures<=2),(failures,result)
            rows.append(dict(failures=failures,rep=rep,attempts=calls[0],ok=ok,elapsed_ms=elapsed))
    return rows
def queue_bench(root):
    rows=[]
    for rep in range(3):
        gate=threading.Event(); cv=threading.Condition(); calls=[]
        def runner(x,token):
            with cv:
                calls.append(x);cv.notify_all()
            if not gate.wait(10): raise TimeoutError("test gate")
            return f"done:{x}"
        with ExecutionService(root/f"queue-{rep}.db",runner=runner,max_workers=2,max_active_runs=100,max_queued_runs=8) as svc:
            try:
                active=[svc.submit(f"active-{i}",idempotency_key=f"active-{i}") for i in range(2)]
                with cv: assert cv.wait_for(lambda:len(calls)==2,timeout=5)
                def submit(i):
                    t=time.perf_counter()
                    try:
                        record=svc.submit(f"task-{i}",idempotency_key=f"task-{i}")
                        return dict(i=i,accepted=True,id=record.id,ms=(time.perf_counter()-t)*1000)
                    except RunLimitExceededError as e:
                        return dict(i=i,accepted=False,kind=e.kind,ms=(time.perf_counter()-t)*1000)
                with ThreadPoolExecutor(max_workers=12) as ex:
                    res=list(ex.map(submit,range(30)))
                accepted=[r for r in res if r["accepted"]]; rejected=[r for r in res if not r["accepted"]]
                assert len(accepted)==8 and len(rejected)==22
                assert all(r["kind"]=="queued" for r in rejected)
                assert len(svc.store.list_queued_ids())==8
                assert all(svc.get_by_idempotency_key(f"task-{r['i']}") is None for r in rejected)
                same=svc.submit(f"task-{accepted[0]['i']}",idempotency_key=f"task-{accepted[0]['i']}")
                assert same.id==accepted[0]["id"]
                t=time.perf_counter();gate.set()
                for rid in [x.id for x in active]+[r["id"] for r in accepted]:
                    assert svc.wait_for_terminal(rid,timeout=10).status.value=="succeeded"
                drain=(time.perf_counter()-t)*1000
                assert len(svc.store.list_queued_ids())==0
                retry=[]
                for r in rejected:
                    t=time.perf_counter();n=svc.submit(f"task-{r['i']}",idempotency_key=f"task-{r['i']}")
                    assert svc.wait_for_terminal(n.id,timeout=5).status.value=="succeeded"
                    retry.append((time.perf_counter()-t)*1000)
                assert len(calls)==32 and len(set(calls))==32
                rows.append(dict(rep=rep,submitted=30,accepted=len(accepted),rejected=len(rejected),queue_cap=8,drain_ms=drain,rejection_ms=stats([r["ms"] for r in rejected]),accepted_submit_ms=stats([r["ms"] for r in accepted]),retried=len(retry),retry_to_terminal_ms=stats(retry),unique_exec=len(set(calls)),duplicate_exec=len(calls)-len(set(calls)),submissions=res))
            finally: gate.set()
    return rows

# Reproduce the performed retry/backpressure experiment only, in a fresh directory.
import sys
root=Path(sys.argv[1]).resolve()
root.mkdir(parents=True,exist_ok=False)
retry=asyncio.run(retry_bench())
queue=queue_bench(root)
payload=dict(environment=dict(platform=platform.platform(),python=sys.version,model_api_calls=0),retry=retry,queue=queue)
(root/"retry-backpressure.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
