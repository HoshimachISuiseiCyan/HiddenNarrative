"""Fetch public snapshots at pinned versions. Extract only comment text, line and hashed thread."""
import hashlib, json, re, shutil, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import zstandard

ROOT=Path(__file__).resolve().parent
URLS={}
for name in ('dev.csv','test.csv'):
    URLS[name]='https://raw.githubusercontent.com/thu-coai/COLDataset/a0c55a945497ab58e94aef491180e1cf88ffb864/COLDataset/'+name
URLS['roles.csv']='https://raw.githubusercontent.com/kimpink98/Cyberbullying-Post-Role-Dataset/209013e6354064dc2b1102bb6d60206f3b89d059/Cyberbullying%20roles%20data_original.CSV'
for i in [1,3]:
    URLS[f'comments-{i}.jsonl']='https://huggingface.co/datasets/KrisTHL181/tieba-sunxiaochuan-ruozhi/resolve/74b1b7110c0b5d9c58720ac96d222e043b14df3f/shards/comments/part-%05d.jsonl.zst'%i
LETTERS=re.compile(r'[a-zA-ZＡ-Ｚａ-ｚ][.．·_\- \t]{0,2}[a-zA-ZＡ-Ｚａ-ｚ]')
REPLY=re.compile(r'^(?:回复\s*)?[@＠][^:：]{1,50}[:：]\s*')
DROP=re.compile(r'回.{0,2}复.*[:：]|^回复|^回覆|https?[:/]|www\.|@|＠|\d{6}|贴吧用户|加群|群号|私信|微信号|QQ号|[<>]|(\S)\1{6,}|[\x00-\x1f\u200b-\u200f\u2028\u2029�]',re.I)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download(name):
    path=ROOT/name
    if path.exists() and name in old:
        assert digest(path)==old[name]['sha256']
        return old[name]
    with TemporaryDirectory(dir=ROOT) as td:
        tmp=Path(td)/'raw'
        for n in range(3):
            try:
                with urllib.request.urlopen(URLS[name],timeout=75) as src,tmp.open('wb') as dest:
                    shutil.copyfileobj(src,dest)
                break
            except Exception:
                if n==2:raise
                time.sleep(2)
        record={'url':URLS[name],'original_sha256':digest(tmp)}
        if name.endswith('.jsonl'):
            out=Path(td)/name
            with zstandard.open(tmp,'rt',encoding='utf8') as stream,out.open('w',encoding='utf8',newline='\n') as dst:
                for idx,line in enumerate(stream):
                    r=json.loads(line)
                    t=REPLY.sub('',r['text']).strip()
                    if not 4<=len(t)<=96 or not LETTERS.search(t) or not re.search('[一-鿿]',t):continue
                    if DROP.search(t) or not t.isprintable():continue
                    group=hashlib.sha256(str(r['tid']).encode()).hexdigest()[:16]
                    dst.write(json.dumps([idx,group,t],ensure_ascii=False)+'\n')
            record['source_lines']=idx+1
        else:out=tmp
        record['sha256']=digest(out)
        if name in old:assert record==old[name],name
        out.replace(path)
        print(name,path.stat().st_size,flush=True)
        return record
if __name__=='__main__':
    index=ROOT/'sources.json'
    old=json.loads(index.read_text('utf8')) if index.exists() else {}
    with ThreadPoolExecutor(5) as pool:
        lock=dict(zip(URLS,pool.map(download,URLS)))
    index.write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
