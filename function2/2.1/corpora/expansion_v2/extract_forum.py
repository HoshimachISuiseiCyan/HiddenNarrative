"""Stream the pinned shards. Keep text and thread group only."""
import re, json, hashlib, zstandard
from collections import Counter
from fetch import BASE
START = re.compile(r'^(?:回复\s*)?[@＠][^:：]{1,50}[:：]\s*')
LETTER=re.compile(r'[A-Za-zＡ-Ｚａ-ｚ][.．·_\- \t]{0,2}[A-Za-zＡ-Ｚａ-ｚ]')
REJECT=re.compile(r'https?[:/]|www\.|@|＠|\d{6}|贴吧用户|加群|群号|私信|微信号|QQ号|[<>]|[\u2028\u2029]',re.I)
if __name__=='__main__':
    for file in sorted((BASE/'forum/shards/comments').glob('*.zst')):
        shard = int(file.name.split('.')[0].split('-')[1])
        freq=Counter()
        with zstandard.open(file, 'rt',encoding='utf8') as stream, (BASE/f'forum/comments-{shard}.jsonl').open('w',encoding='utf8') as out:
            for n,line in enumerate(stream):
                if not LETTER.search(line): continue
                r=json.loads(line)
                t=START.sub('',r['text']).strip()
                if not 5<=len(t)<=135 or not LETTER.search(t) or not re.search('[一-鿿]',t) or REJECT.search(t):continue
                if not t.isprintable():continue
                group=hashlib.sha256(str(r['tid']).encode()).hexdigest()[:16]
                out.write(json.dumps([n,group,t],ensure_ascii=False)+'\n')
                freq.update(re.findall('[a-z]{2,}',t.lower()))
        print(file.name,n,freq.most_common(32))
