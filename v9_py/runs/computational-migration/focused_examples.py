"""Small deterministic correctness examples; no benchmark protocols."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from v9_py.src.workflow import RCA
from v9_py.src.primitives.integer import integer
from v9_py.task.negation import negation_task
from v9_py.task.squaring import squaring_task
from v9_py.task.reuse import reuse_task, DevelopUntilReuse
from v9_py.tests.test_src_indexed_completion import task_for
from v9_py.tests.test_src_pair_completion import RootMethods

records=[]
def run(name,task,policies=None):
    engine=RCA(task,policies=policies)
    state=engine.run()
    metrics={}
    for observations in (task.fit,task.verification):
        outputs=engine.observe(state.program,observations.scope).values
        loss=task.objective.loss(outputs,observations.targets)
        metrics[str(observations.scope.partition)]={'mean_loss':float(np.mean(loss)), 'zero_loss_rows':int(np.count_nonzero(loss==0)), 'rows':len(loss)}
    records.append({'name':name,'program':repr(state.program),'rank':state.rank,'services':engine.budget.services,
        'termination':'satisfied' if engine.policies.should_stop(state,task) else 'budget' if not engine.budget.available() else 'exhausted',
        'revisions':state.revision,'metrics':metrics})
run('negation',negation_task())
run('noisy-square',squaring_task())
run('acquired-fourth-power',reuse_task(),DevelopUntilReuse())
for name,target in [('int.add',lambda x:x[:,0]+x[:,1]),('int.sub',lambda x:x[:,0]-x[:,1]),
                    ('int.absdiff',lambda x:abs(x[:,0]-x[:,1])),('int.minimum',lambda x:np.minimum(x[:,0],x[:,1]))]:
    task=task_for(target,200)
    task=replace(task,language=(replace(integer,definitions=tuple(d for d in integer.definitions if d.name==name)),
                              replace(task.language[1],definitions=task.language[1].definitions[:1])))
    run(name,task,RootMethods(service_width=4))
path=Path(__file__).with_name('examples.json')
path.write_text(json.dumps(records,indent=2)+'\n')
for record in records:
    print(record['name'], record['services'], record['termination'], record['metrics'])
