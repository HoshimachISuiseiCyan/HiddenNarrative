"""只在评估完成后分析同分区的两次发布。严格按行核对 ID、正文和答案。"""
from pathlib import Path
from collections import Counter
import json
import sys
import csv
import hashlib
import joblib

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import training_job as jobs
import detector
from phonetics import compare
from spans.model import read_posts, evaluate
import training_plan as plans

OLD='20261215-171103-a0b4c486'

def load(p):
    return json.loads(p.read_text(encoding='utf8'))

def stats(rows):
    t=Counter((r['label'],r['prediction']['vote']) for r in rows)
    tp,fp=t[1,1],t[0,1]
    fn=t[1,0]+t[1,-1]
    tn=t[0,0]+t[0,-1]
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,abstain=t[0,-1]+t[1,-1],
                f1=2*tp/max(1,2*tp+fp+fn),precision=tp/max(tp+fp,1),
                recall=tp/max(tp+fn,1),accuracy=(tp+tn)/len(rows))

def run():
    state=jobs.status()
    assert state['state']=='done' and state['version']==jobs.version()
    model=joblib.load(detector.HEAD)
    assert model['revision']==detector.FORMAT and model['training_run']==state['run']
    assert model['head']['policy']=='context-v2'
    current=jobs.JOBS/state['run']
    old=jobs.JOBS/OLD
    assert jobs.version(current/'previous.joblib')==state['base']
    plan=plans.build(model)
    assert model['training_digest']==plan['digest']==state['digest']
    manifest=load(current/'manifest.json')
    assert len([r for r in manifest if not r['skip']])==len(model["used_keys"])==state["total"]
    assert all(r['weight']==model['weak_weight'] for r in manifest if r['kind'] in (plans.POOL,plans.TEACHER))
    data=load(current/'test_predictions.json')
    prev=load(old/'test_predictions.json')
    seeds=load(current/'seed_predictions.json')
    actual=read_posts(ROOT/'data'/'test')
    for aa,bb,cc,dd in zip(prev,data,seeds,actual,strict=True):
        for key in ("id","text","spans","family"):
            assert aa[key]==bb[key]==cc[key]==dd[key]
        for detail in bb['prediction']['details']:
            a,b=detail['span']
            assert detail['原词']==bb['text'][a:b]
            if detail['判断']=='命中':
                assert compare(detail['原词'],detail['还原'])[0]
                assert detail['span'] in bb['prediction']['spans']
    for group,filename in [(data,current/'metrics.json'),(prev,old/'metrics.json'),(seeds,current/'seed_metrics.json')]:
        rec=load(filename)
        for k,v in stats(group).items():assert abs(v-rec[k])<1e-10,k
    assert evaluate(data,[r['prediction'] for r in data],model)==load(current/'metrics.json')['spans']
    result={}
    for key,group in [('旧版',prev),('新版',data),('新版不加弱标签',seeds)]:
        result[key]=stats(group)
    report=dict(results=result,changes=dict(Counter(
        a['result']+' → '+b['result'] for a,b in zip(prev,data))),
        train_used=state['counts'],model_sha256=state['version'],
        checkpoints={part:hashlib.sha256((ROOT/'data'/part/'import_v1.jsonl').read_bytes()).hexdigest()
                     for part in ('test','dev')})
    report['novel_to_both']=dict()
    # 只按旧版和新版训练中都没出现的相同片段比较，避免不同分母。
    previous=joblib.load(current/'previous.joblib')
    seen=model['seen_terms'] | previous['seen_terms']
    for name,group in [('旧版',prev),('新版',data)]:
        novel=[(r,[a,b]) for r in group for a,b in r['spans'] if r['text'][a:b] not in seen]
        report['novel_to_both'][name]=dict(total=len(novel),hits=sum(x in r['prediction']['spans'] for r,x in novel))
    (current/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    def join(t,loc):
        return ' · '.join(t[a:b] for a,b in loc)
    def safe(v):
        return "'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v
    with (current/'逐帖对比.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['新版判断','旧版判断','编号','原帖','参考票','旧版票','新版票','无弱标对照票',
                         '参考片段','旧版圈词','新版圈词','片段分','复核详情','来源'])
        for a,b,c in sorted(zip(prev,data,seeds),key=lambda abc:(
                ['误报','漏报','命中','正确未命中'].index(abc[1]['result']),abc[1]['result']==abc[0]['result'])):
            x,y,z=(q['prediction'] for q in (a,b,c))
            t=b['text']
            notes=' | '.join(d['原词']+' → '+d['还原']+' · '+d['核对'] for d in y['details'])
            writer.writerow(map(safe,[b['result'],a['result'],b['id'],t,b['label'],x['vote'],y['vote'],z['vote'],
                                        join(t,b['spans']),join(t,x['spans']),join(t,y['spans']),y['score'],notes,b['source']]))
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print("当前版本片段",load(current/'metrics.json')['spans'])

if __name__=='__main__':run()
