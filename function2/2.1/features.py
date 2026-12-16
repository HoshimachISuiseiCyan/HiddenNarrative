"""CNMBERT 首字母多掩码编码。特征缓存只依赖正文、候选坐标与底座，不写入标签。"""
from collections import defaultdict
from contextlib import closing
from threading import Lock
from hashlib import sha256
import json
import sqlite3
import numpy as np
from download_model import MODEL_DIR, REVISION, ROOT
from spans.model import candidates, initials

CACHE=ROOT/"cache"/"initials.sqlite3"
FORMAT="v1-"+REVISION
DIM=768*3

def get_key(text,a,b):
    return sha256(json.dumps([FORMAT,text,a,b]).encode()).digest()

class Features:
    def __init__(self):
        self.model=None
        self.lock=Lock()

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import BertTokenizerFast, BertForMaskedLM
        from pypinyin import pinyin,Style
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        if self.device=="cpu":
            torch.set_num_threads(min(5,torch.get_num_threads()))
        tok=BertTokenizerFast.from_pretrained(MODEL_DIR,local_files_only=True)
        vocab=defaultdict(list)
        for word,idx in tok.get_vocab().items():
            if len(word)==1 and "一"<=word<="鿿":
                for c in set(pinyin(word,style=Style.FIRST_LETTER,heteronym=True)[0]):
                    vocab[c].append(idx)
        model=BertForMaskedLM.from_pretrained(MODEL_DIR,local_files_only=True,use_safetensors=True)
        self.tokenizer=tok
        self.allow={k:np.array(sorted(v)) for k,v in vocab.items()}
        self.model=model.eval().requires_grad_(False).to(device=self.device,dtype=torch.float16 if self.device=="cuda" else torch.float32)

    def batch(self,items):
        with self.lock:
            self.load()
        import torch
        inputs=[]; locs=[]; tok=self.tokenizer
        for t,a,b in items:
            # 始终单独分词左右文，避免多字母词元或 emoji 使掩码位置错位。
            left=tok.encode(t[max(0,a-120):a],add_special_tokens=False)[-48:]
            right=tok.encode(t[b:b+120],add_special_tokens=False)[:48]
            ab=initials(t[a:b])
            mid=[ord(c)-96 for c in ab]
            inputs.append([tok.cls_token_id,*left,*mid,*right,tok.sep_token_id])
            locs.append((1+len(left),ab))
        ids=torch.zeros((len(inputs),max(map(len,inputs))),dtype=torch.long)
        mask=torch.zeros_like(ids)
        indices=[]
        for i,row in enumerate(inputs):
            ids[i,:len(row)]=torch.tensor(row)
            mask[i,:len(row)]=1
            j,ab=locs[i]
            indices.extend((i,k) for k in range(j,j+len(ab)))
        with torch.inference_mode():
            out=self.model.bert(input_ids=ids.to(self.device),attention_mask=mask.to(self.device),output_hidden_states=True)
            ii,jj=zip(*indices)
            logits=self.model.cls(out.last_hidden_state[list(ii),list(jj)]).float().cpu().numpy()
            middle=out.hidden_states[8].float().cpu().numpy()
            final=out.last_hidden_state.float().cpu().numpy()
        start=0
        for i,(j,ab) in enumerate(locs):
            end=j+len(ab)
            feat=np.concatenate((middle[i,j:end].mean(0),final[i,j:end].mean(0),
                                 (middle[i,j-1]+middle[i,end])/2))
            paths=[("",0.)]
            for c in ab:
                scores=logits[start];start+=1
                allowed=self.allow.get(c)
                if allowed is None:
                    paths=[]
                    continue
                best=allowed[np.argsort(scores[allowed])[-4:]]
                variants=tok.convert_ids_to_tokens(best.tolist())
                paths=sorted([(s+ch,v+float(scores[idx])) for s,v in paths
                              for ch,idx in zip(variants,best)],key=lambda x:-x[1])[:3]
            yield feat,[x[0] for x in paths]

    def extract(self,texts,progress=None):
        mapping={};todo=[]
        for i,t in enumerate(texts):
            for a,b in candidates(t):
                k=get_key(t,a,b)
                if k not in mapping:
                    todo.append((k,t,a,b))
                mapping[k]=None
        CACHE.parent.mkdir(exist_ok=True)
        with closing(sqlite3.connect(CACHE,timeout=25)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS vectors(k BLOB PRIMARY KEY, feature BLOB, guesses TEXT)")
            missing=[]
            for k,t,a,b in todo:
                row=db.execute("SELECT feature,guesses FROM vectors WHERE k=?",(k,)).fetchone()
                if row and len(row[0])==4*DIM:
                    mapping[k]=(np.frombuffer(row[0],dtype=np.float32),json.loads(row[1]))
                else:
                    missing.append((k,t,a,b))
            missing.sort(key=lambda x:len(x[1]))
            for i in range(0,len(missing),32):
                group=missing[i:i+32]
                batch=list(self.batch([row[1:] for row in group]))
                with db:
                    for (k,*_), (feat,guesses) in zip(group,batch,strict=True):
                        mapping[k]=(feat,guesses)
                        db.execute("INSERT OR REPLACE INTO vectors VALUES(?,?,?)",(k,feat.tobytes(),json.dumps(guesses)))
                if progress:progress(10+int(65*(i+len(group))/len(missing)),f"编码缩写语境 {i+len(group):,} / {len(missing):,}")
        return [(i,a,b,*mapping[get_key(t,a,b)]) for i,t in enumerate(texts) for a,b in candidates(t)]
