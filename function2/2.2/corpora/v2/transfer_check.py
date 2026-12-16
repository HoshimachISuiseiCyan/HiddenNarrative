"""域外诊断。HR 帖级冒犯标签与本地片段定义不同，不作为 2.2 的选择标准。"""
from pathlib import Path
from collections import defaultdict,Counter
import json, os, sys
import joblib

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from spans.model import text_key, read_posts
import training_job as jobs
import detector

def main():
    model=joblib.load(detector.HEAD)
    assert model['head'].get('policy')=='context-v2'
    folder=jobs.JOBS/model['training_run']
    # 只读已冻结的当前模型。训练时的缓存里只有按原文散列的 Qwen 分类结果。
    os.environ['FN22_TRAIN_CACHE']='1'
    blocked=set()
    for s in ('unlabeled','train','dev','test'):
        for r in read_posts(ROOT/'data'/s):
            blocked.add(text_key(r['text']))
            if r.get('original'):blocked.add(text_key(r['original']))
    pcr=json.loads((ROOT/'corpora/v1/source/pcr.json').read_text('utf-8-sig'))
    groups=defaultdict(list)
    for i,row in enumerate(pcr):
        if row['strategy']=='HR' and text_key(row['text']) not in blocked:
            groups[text_key(row['text'])].append((i,row))
    samples=[group[0] for group in groups.values()
             if len({r['offensive_label'] for i,r in group})==1]
    t=Counter()
    records=[]
    for i,r in samples:
        out=detector.Detector().predict([r['text']],model)[0]
        label=int(r['offensive_label'])
        t[label,out['vote']]+=1
        records.append(dict(index=i,offensive_label=label,vote=out['vote'],spans=out['spans']))
    tp,fp=t[1,1],t[0,1]
    fn,tn=t[1,-1]+t[1,0],t[0,-1]+t[0,0]
    info=dict(dataset="PCR-ToxiCN HR",label="upstream offensive_label",n=len(samples),
              tp=tp,fp=fp,fn=fn,tn=tn,abstain=t[1,-1]+t[0,-1],
              precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))
    print(info)
    (folder/'transfer_diagnostic.json').write_text(json.dumps(dict(info=info,results=records),
                                                            ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
