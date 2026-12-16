"""Extra validation-only domain. Do not store site account IDs or use any prediction."""
import csv, json, tempfile, urllib.request, shutil, time
from sample import ROOT, Gate, lines, key, terms, nice, read, digest, old, CORE, AUX, SCCD, csvrows
from collections import Counter
URL='https://huggingface.co/datasets/Zhangzhe197/HupuJudge/resolve/0e87734f97eb40b56bc43b10374ad68c42bbd216/allTable.csv'
if __name__=='__main__':
    from build import samples
    target=ROOT/'hupu.jsonl'
    index=ROOT/'hupu-source.json'
    if target.exists() and index.exists() and digest(target)==read(index)['sha256']: print('verified');raise SystemExit
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        raw=ROOT/td/'all.csv'
        for attempt in range(3):
            try:
                with urllib.request.urlopen(URL,timeout=100) as stream,raw.open('wb') as w:
                    shutil.copyfileobj(stream,w)
                if raw.stat().st_size!=222853095:raise ValueError(raw.stat().st_size)
                break
            except Exception:
                if attempt==2:raise
                time.sleep(2)
        print('Downloaded pinned snapshot',flush=True)
        import re
        allowed=CORE|{'cs','bb','xxn','cjb','bt','sz','byd'}
        hits=[];seen=set()
        for i,r in enumerate(csvrows(raw)):
            t=(r['commentContent'] or '').strip()
            if not 4<=len(t)<=26 or not re.search('[A-Za-zＡ-Ｚａ-ｚ]',t) or not nice(t):continue
            ts=terms(t)
            if len(ts)!=1 or ts[0] not in allowed:continue
            # Keep one item per account if available.
            account=r['commentUserId']
            if not account or account in seen:continue
            seen.add(account)
            hits.append((i,t))
        print('Candidates',len(hits),Counter(terms(t)[0] for _,t in hits).most_common(34),flush=True)
        gate=Gate()
        for rows in old().values():
            for a in rows:
                gate.add(a['text'])
                gate.keys.add(a.get('family'))
                if a.get('original'):gate.add(a['original'])
        for a in read(ROOT.parent/'pcr.json'):gate.add(a['text'])
        for a in lines(ROOT.parent/'origin_spans.jsonl'):gate.add(a['text'])
        for a in lines(ROOT.parent/'reserved.jsonl'):gate.keys.add(a)
        for _,a in samples():gate.add(a['text'])
        counts=Counter()
        queue=[]
        for i,t in sorted(hits,key=lambda r:key(r[1])):
            term=terms(t)[0]
            if counts[term]>=20 or gate.collision(t):continue
            gate.add(t)
            counts[term]+=1
            queue.append([i,t])
        buf=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in queue)
        dst=ROOT/td/'q'
        dst.write_text(buf,encoding='utf8',newline='\n')
        meta=dict(url=URL,original_sha256=digest(raw),sha256=digest(dst),size=len(queue))
        if index.exists():assert read(index)==meta
        dst.replace(target)
        index.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
        print(meta)
