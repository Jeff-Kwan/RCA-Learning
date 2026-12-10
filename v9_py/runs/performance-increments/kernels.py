"""Isolated before/after pair-registration measurement; no learner scheduling."""
from dataclasses import replace
from pathlib import Path
from time import process_time
import json, statistics, subprocess, sys, types
import numpy as np
from v9_py.src.primitives import matching
from v9_py.src.primitives.integer import INTEGER
from v9_py.src.representation import Value, Context, Hypothesis
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.tests.test_src_indexed_completion import task_for

old=types.ModuleType('v9_py.src.primitives.before_optimization')
old.__package__='v9_py.src.primitives';sys.modules[old.__name__]=old
exec(compile(subprocess.check_output(['git','show','cd5d2b0:v9_py/src/primitives/matching.py'],text=True),'cd5d2b0:matching.py','exec'),old.__dict__)
engine=RCA(task_for(lambda x:x[:,0],0));engine.run();engine.budget.limits=Budget(work=1000)
for number in range(64):
    term=Value(INTEGER,number);engine.state.frontier.remember(term);engine.observe(term,engine.task.fit.scope)
context=Context(0);requirement=engine.derive_requirement(context,engine.task.fit.scope)
request=engine.request(requirement,Hypothesis(engine.state.program,context))
records=[]
for label,module,width in [('original',old,1),('vectorized',matching,64)]:
    for trial in range(5):
        engine._indexes.clear()
        work=0;start=process_time()
        iterator=module.pair_matches(replace(request,work_limit=width),'int.add',INTEGER,np.add,np.subtract)
        while True:
            event=next(iterator);work+=event.work
            bank=request.index(('raw',INTEGER,module.signature),lambda:None)
            pairs=bank.pairs.get(('int.add',module.signature))
            if pairs is not None and len(pairs['recipes'])==4096:break
        elapsed=process_time()-start
        arrays={id(recipe[2]):recipe[2] for recipe in pairs['recipes']}
        records.append(dict(version=label,trial=trial,cpu_seconds=elapsed,logical_work=work,
                            retained_pair_value_bytes=sum(a.nbytes for a in arrays.values()),pairs=4096))
    print(label,statistics.median(r['cpu_seconds'] for r in records if r['version']==label)*1000,'ms',records[-1])
Path(__file__).with_name('kernels.json').write_text(json.dumps(records,indent=2)+'\n')
