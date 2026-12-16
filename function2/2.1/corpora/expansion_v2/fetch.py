"""Download immutable upstream corpus snapshots. No credentials required."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, time, urllib.request

BASE = Path(__file__).resolve().parent
FILES = {}
def github(folder, repo, rev, names):
    for name in names:
        FILES[folder + '/' + name.split('/')[-1]] = 'https://raw.githubusercontent.com/' + repo + '/' + rev + '/' + name
github('ted','yiyepianzhounc/TED-SCL','5407a26bb8f29e8f546bd67f711465f8c38ebf30',['train.csv','eval.csv','test.csv','eu-pairs.csv','README.md','LICENSE'])
github('toxi','DUT-lujunyu/ToxiCN','91d8f6a449967bd310364544d535d6310e45043b',['ToxiCN_ex/ToxiCN/data/'+name+'.json' for name in ('train','test')]+['README.md'])
github('weibo','NijiaLu/BullyDataset','63afc7cb6c1bfb098dd2384ad41b1a289c57b299',['weibo_media.txt','weibo_supplyment.txt','README.md'])

def forum(shard):
    FILES['forum/'+shard] = 'https://huggingface.co/datasets/KrisTHL181/tieba-sunxiaochuan-ruozhi/resolve/74b1b7110c0b5d9c58720ac96d222e043b14df3f/' + shard
forum('README.md')
forum('shards/comments/part-00000.jsonl.zst')

forum('shards/comments/part-00006.jsonl.zst')
github('sccd','STAIR-BUPT/SCCD','cf4015b802cabd651885211dc382152c1a270c31',['comments.csv','README.md'])

github('rewrite','PostMindLab/ToxiRewriteCN','d42f2412d159502c7e1ef3d00700affa7fb3509b',['data/ToxiRewriteCN.json','data/train_1000.json','data/test_556.json','LICENSE'])

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def get_file(name):
    file = BASE / name
    file.parent.mkdir(exist_ok=True,parents=True)
    if not file.exists():
        for n in range(3):
            try:
                with urllib.request.urlopen(FILES[name],timeout=75) as data:
                    buf = data.read()
                    if not buf or buf.startswith(b'<!DOCTYPE'): raise ValueError(name)
                file.write_bytes(buf)
                break
            except Exception:
                if n == 2: raise
                time.sleep(2)
    return dict(url=FILES[name],sha256=digest(file),size=file.stat().st_size)

if __name__ == '__main__':
    lock = BASE/'sources.json'
    old = json.loads(lock.read_text('utf8')) if lock.exists() else {}
    with ThreadPoolExecutor(6) as ex:
        new = dict(zip(FILES,ex.map(get_file,FILES)))
    for name in old:
        assert new[name]==old[name],name
    lock.write_text(json.dumps(new,indent=2,ensure_ascii=False)+'\n','utf8')
    print('Verified', len(new),'files')
