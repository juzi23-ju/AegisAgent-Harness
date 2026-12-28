import json,pytest,subprocess,time
from pathlib import Path
from tests.test_ledger_recovery import new_control_store, test_reconcile_after_process_exits_following_external_commit as scenario
rows=[]
@pytest.mark.parametrize('rep',range(10))
def test_restart(rep,new_control_store,monkeypatch):
 original=subprocess.run
 marks=[]
 def timed(*a,**kw):
  r=original(*a,**kw)
  if r.returncode==42: marks.append(time.perf_counter())
  return r
 monkeypatch.setattr(subprocess,'run',timed)
 scenario(new_control_store)
 assert len(marks)==1
 rows.append(dict(rep=rep+1,post_exit_ms=(time.perf_counter()-marks[0])*1000))
 Path('../perf-5a8b61b/crash.json').write_text(json.dumps(rows,indent=2))
