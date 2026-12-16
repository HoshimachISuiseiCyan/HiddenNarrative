"""Recalibrate a matching 2.1 model when only the dev/test sets changed."""
import json, sys, time
from fetch import ROOT, digest
sys.path.insert(0,str(ROOT.parents[1]))
import training_job as jobs
import training_plan as plans
if __name__=='__main__':
    manifest=json.loads((ROOT/'manifest.json').read_text('utf8'))
    for n,v in {**manifest['old_files'],**manifest['outputs']}.items():
        assert digest(plans.DATA/n)==v,n
    expected=json.loads((ROOT/'before.json').read_text('utf8'))
    assert jobs.version()==expected['version']
    run=jobs.start(expected['version'], plans.build(None)['digest'],recalibrate=True)
    prev=''
    while True:
        st=jobs.status()
        if st.get('run')!=run:raise RuntimeError('Job changed')
        if st['text']!=prev:
            print(run,st['text'],flush=True)
            prev=st['text']
        if st['state']=='done':break
        if st['state']!='running':raise RuntimeError(prev)
        time.sleep(1)
