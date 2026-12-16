"""Download only static public text resources. Keep the raw forum shards in temporary storage."""
import json, hashlib, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SRC=HERE/'source'
TEMP=ROOT/'cache'/'forum_download'
REV='74b1b7110c0b5d9c58720ac96d222e043b14df3f'
REPO='KrisTHL181/tieba-sunxiaochuan-ruozhi'
TED='https://raw.githubusercontent.com/thomasyyyoung/ToxiBenchCN/b1e6922487785aec59841bfb909bf40326174373/CNTP_dataset/'
HED='https://raw.githubusercontent.com/sjie320/HED_COLDataset/43431e81902d4419e28a332a5280c312e5277e68/'
BULLY='https://raw.githubusercontent.com/NijiaLu/BullyDataset/63afc7cb6c1bfb098dd2384ad41b1a289c57b299/'
COLD='https://raw.githubusercontent.com/thu-coai/COLDataset/a0c55a945497ab58e94aef491180e1cf88ffb864/COLDataset/'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    SRC.mkdir(exist_ok=True)
    TEMP.mkdir(parents=True,exist_ok=True)
    url={'cntp.json':TED+'perturbed_data/homo_toxi_transform.json','toxic.json':TED+'toxic_base.json','normal.json':TED+'non_toxic_base.json',
         'weibo_media.txt':BULLY+'weibo_media.txt','weibo_supplyment.txt':BULLY+'weibo_supplyment.txt',
         'pcr.json':'https://huggingface.co/datasets/UTSNLPGroup/PCR-ToxiCN/resolve/eb6839b592fe94091ce305c9a21c3bf2686a4c31/PCR-ToxiCN.json'}
    for split in ('train','dev','test'):
        url[f'hed_{split}.csv']=HED+'dataset/'+split+'.csv'
        url[f'orig_{split}.csv']=HED+'traceability/sampled_'+split+'_data.csv'
        url[f'cold_{split}.csv']=COLD+split+'.csv'
    meta=requests.get(f'https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true',timeout=20).json()
    hashes={}
    for d in meta['siblings']:
        name=d['rfilename']
        if '/comments/' in name or '/posts/' in name or name=='README.md':
            k=("post-" if "/posts/" in name else "")+Path(name).name
            url[k]=f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}'
            if 'lfs' in d:hashes[k]=d['lfs']['sha256']
    index=HERE/'sources.json'
    old=json.loads(index.read_text('utf8')) if index.exists() else {}
    def get(k):
        dest=(TEMP if k.endswith('.zst') else SRC)/k
        expected=hashes.get(k) or old.get(k,{}).get('sha256')
        if not dest.exists() or (expected and digest(dest)!=expected):
            stage=dest.with_suffix(dest.suffix+'.part')
            for i in range(4):
                try:
                    with requests.get(url[k],stream=True,timeout=(15,100)) as r:
                        r.raise_for_status()
                        with stage.open('wb') as f:
                            for b in r.iter_content(256*1024):f.write(b)
                    if expected and digest(stage)!=expected:raise ValueError(k+' mismatch')
                    stage.replace(dest)
                    break
                except Exception as exc:
                    if i==3:raise
                    print('retry',k,type(exc).__name__,flush=True)
                    time.sleep(2)
        info=dict(url=url[k],sha256=digest(dest),bytes=dest.stat().st_size)
        print(k, info['bytes'],flush=True)
        return info
    with ThreadPoolExecutor(5) as pool:
        result=dict(zip(url,pool.map(get,url),strict=True))
    index.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
