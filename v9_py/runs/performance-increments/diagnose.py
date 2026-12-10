"""Repeated diagnostics; task data and scoring remain outside the learner."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import process_time, perf_counter
import statistics
from v9_py.tasks import protocol
from v9_py.tasks.__main__ import declare_task, metrics, SPLITS
from v9_py.src.workflow import RCA
from v9_py.src.scheduler import Budget
from v9_py.src.representation import Observations, ObservationScope

parser=argparse.ArgumentParser();parser.add_argument('label');parser.add_argument('--mode',default='both');args=parser.parse_args()
records=[]
for case in ('source_0','sequence','narrow_xor2','parity3','nested_arithmetic'):
    suite='streams' if case=='source_0' else 'standalone'
    seed,group,seconds,spec=next(protocol.groups('historical',suite,(401,)))
    row=next(row for row in protocol.data(suite,seed,group,spec,range(4)) if row[0]==case)
    for mode in (('fixed','timed') if args.mode=='both' else (args.mode,)):
        for trial in range(3):
            task=declare_task((row,),seconds)
            if mode=='fixed': task=replace(task,budget=Budget(work=650))
            engine=RCA(task);cpu=process_time();wall=perf_counter();state=engine.run()
            cpu=process_time()-cpu;wall=perf_counter()-wall
            scores={split:metrics(engine.computation.evaluate(state.program,Observations(ObservationScope(split),row[1][part],row[2][part])).values,row[2][part]) for part,split in enumerate(SPLITS)}
            key=engine.computation.structural_key
            trajectory=repr((key(state.program),tuple(state.frontier.terms),state.revision,len(state.evidence)))
            records.append(dict(case=case,mode=mode,trial=trial,cpu=cpu,wall=wall,exact=all(s['exact'] for s in scores.values()),scores=scores,services=engine.budget.services,revisions=state.revision,evidence=len(state.evidence),frontier=len(state.frontier.terms),fingerprint=hashlib.sha256(trajectory.encode()).hexdigest()))
        last=records[-3:];print(case,mode,round(statistics.median(r['cpu'] for r in last)*1000,2),'ms',sum(r['exact'] for r in last),'/3',flush=True)
Path(__file__).with_name(args.label+'.json').write_text(json.dumps(records,indent=2)+'\n')
