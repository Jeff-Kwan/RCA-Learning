"""Instrumented prerequisite timing; not an unprofiled performance comparison."""
from pathlib import Path
import json
from time import process_time
from v9_py.tasks import protocol
from v9_py.tasks.__main__ import declare_task, encode, metrics, SPLITS
from v9_py.src.workflow import RCA
from v9_py.src.telemetry import Telemetry
from v9_py.src.representation import Application, Input, Value, Observations, ObservationScope
from v9_py.src.primitives.integer import INTEGER

reports=[]
for case in ('source_0','sequence','narrow_xor2','parity3','nested_arithmetic'):
    suite='streams' if case=='source_0' else 'standalone'
    seed,group,seconds,spec=next(protocol.groups('historical',suite,(401,)))
    row=next(r for r in protocol.data(suite,seed,group,spec,range(4)) if r[0]==case)
    target=next(entry[1] for entry in spec if entry[0]==case)
    task=declare_task((row,),seconds)
    collector=Telemetry()
    class Trace(RCA):
        def initialize(self):
            state=super().initialize();self.seen={};self.components={};self.required=[]
            def translate(node):
                source=Input(task.input_type)
                if node.op=='input':return source
                if node.op in ('read','sum_window'):
                    name='seq16.'+node.op;arguments=(source,*(Value(INTEGER,n) for n in node.args))
                elif node.op=='shift':
                    name='seq16.shift';arguments=(translate(node.args[0]),Value(INTEGER,node.args[1]))
                else:
                    name=({'sub_seq':'seq16.sub'}|{op:'int.'+op for op in ('add','sub','minimum','lt','select')}).get(node.op,node.op)
                    arguments=tuple(translate(arg) for arg in node.args)
                term=Application(name,arguments,state.language.definition(name).output)
                return term
            root=translate(target)
            for path,term in self.computation.occurrences(root):
                if path and isinstance(term,Application):
                    key=self.computation.structural_key(term)
                    self.components[key]={'term':encode(term),'first_cpu':None}
                    if len(path)==1:self.required.append(key)
            return state
        def step(self,item):
            super().step(item)
            for kind,bucket in self.state.frontier.buckets.items():
                for term in bucket[self.seen.get(kind,0):]:
                    component=self.components.get(self.computation.structural_key(term))
                    if component is not None and component['first_cpu'] is None:
                        component['first_cpu']=self.budget.cpu_elapsed()
                self.seen[kind]=len(bucket)
    engine=Trace(task,telemetry=collector);state=engine.run();report=collector.report()
    components=[engine.components[k]['first_cpu'] for k in engine.required]
    ready=max(components) if components and all(t is not None for t in components) else None
    first=report['progress']['first_satisfactory_incumbent']
    solved=all(metrics(engine.computation.evaluate(state.program,Observations(ObservationScope(split),row[1][i],row[2][i])).values,row[2][i])['exact'] for i,split in enumerate(SPLITS))
    reports.append({'case':case,'exact_all_partitions':solved,'components':list(engine.components.values()),
        'direct_operands_ready_cpu':ready,'first_solution_cpu':None if first is None else first['cpu_seconds'],
        'ready_to_solution_cpu':None if ready is None or first is None else first['cpu_seconds']-ready,'telemetry':report})
    print(case,'all partitions exact',solved,'direct operands ready',ready,'solution',None if first is None else first['cpu_seconds'])
Path(__file__).with_name('components.json').write_text(json.dumps(reports,indent=2)+'\n')
