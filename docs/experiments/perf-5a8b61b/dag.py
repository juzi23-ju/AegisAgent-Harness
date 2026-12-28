import asyncio, json, tempfile
from pathlib import Path
from scripts.benchmarks.dag_matrix import workload, measure, LightDAG
async def main():
 rows=[]
 for rep in range(3):
  for shape in ['wide','fork_join','chain']:
   for n in [[1,4,8],[4,8,1],[8,1,4]][rep]:
    with tempfile.TemporaryDirectory() as tmp:
     d=await measure(LightDAG,tmp,workload(shape,'uniform',20261228),n)
     d.pop('intervals')
     rows.append(dict(shape=shape,workers=n,rep=rep+1,**d))
     Path('../perf-5a8b61b/dag.json').write_text(json.dumps(rows,indent=2))
 print(len(rows))
asyncio.run(main())
