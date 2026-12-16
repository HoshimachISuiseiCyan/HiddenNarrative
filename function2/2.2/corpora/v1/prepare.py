from suggest import *
def prepare():
    frozen={k:set(v) for k,v in read(HERE/'reserved.json').items()}
    hist=frozen['texts']
    old_groups=frozen['groups']
    old_threads=frozen['threads']
    allrows=[]
    stats=Counter()
    def check(uid,g,t,votes=''):
        if g in old_threads or len(norm(t))<5:return
        ms=marks(t)
        if not votes and not ms and not DIRECT.search(t) and not EXTRA.search(t) and int(uid.split('-')[1])%71:return
        if hashed(stable(t)) in hist or key(t) in old_groups:return
        if len(pt:=template(t))>=6 and hashed(pt) in frozen['templates']:return
        if votes and votes not in ('111','000'):return
        row=[uid,g,t,votes,ms]
        allrows.append(row)
        kind=('H' if votes else 'F')+(votes or '')
        stats[kind]+=1
        if ms:
            stats[kind+' possible']+=1
            if acceptable(t,ms,False):
                stats[kind+' good']+=1
                if acceptable(t,ms,True): stats[kind+' strong']+=1
    for uid,t,v in weibo():check(uid,None,t,v)
    for uid,g,t in forums():check(uid,g,t)
    print(stats)
    print(Counter(y for _,g,t,v,ms in allrows if not v and ms and acceptable(t,ms,False) for a,b,y in ms))
    save(HERE/'candidates.jsonl',allrows)
if __name__=='__main__':prepare()
