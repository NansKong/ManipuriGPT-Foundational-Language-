"""Build a reproducible, split-isolated English to Mayek experiment."""
import re, json, random, collections, hashlib
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from app.sft.splits import canonical

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'artifacts/models/meitei-lon-v1.7-mayek-25ep/mni-Mtei'
OUT = ROOT / 'artifacts/models/meitei-lon-v1.8-mayek-500'
CORPUS = ROOT / 'artifacts/training/meitei-lon'
SOURCE = next((ROOT/'cache/datasets').glob('Day*english-to*/**/*-train.arrow')).parent
RULES = [
 ('is located in','is situated in','lies in'),('is situated in','is located in','lies in'),
 ('is a city in','is a city located in','is a city situated in'),
 ('is a town in','is a town located in','is a town situated in'),
 ('is a village in','is a village located in','is a village situated in'),
 ('is part of','forms part of','is a part of'),
 ('is also known as','is also called','also goes by the name of'),
 ('is known as','is called','goes by the name of'),
 ('is called','is known as','goes by the name of'),
 ('is one of the','is among the','is counted among the'),
 ('was one of the','was among the','was counted among the'),
 ('is made up of','consists of','is composed of'),
 ('consists of','is made up of','is composed of'),
 ('is the capital of','serves as the capital of','is the capital city of'),
 ('is mainly','is primarily','is chiefly'),
 ('is mostly','is mainly','is largely'),
 ('is usually','is generally','is typically'),
 ('are usually','are typically','are generally'),
 ('is often','is frequently','is often'), 
 ('is not',"isn't",'is not'),('are not',"aren't",'are not'),
 ('did not',"didn't",'did not'),('does not',"doesn't",'does not'),
 ('is very','is extremely','is very'),
 ('is currently','is presently','is currently'),
 ('is now','is currently','is now'),
 ('is sometimes','is occasionally','is sometimes'),
 ('is still','is still','is still'),
 ('is widely','is widely','is widely'),
 ('is famous for','is well known for','is renowned for'),
 ('is known for','is noted for','is known for'),
 ('is based on','has its basis in','is based on'),
 ('is important to','is important to','is important to'),
 ('has a population of','has a population numbering','has a population of'),
 ('is used for','is used for','is used for'),
 ('can also','can also','can also'),
 ('was also','was also','was also'),
 ('are also','are also','are also'),
 ('is also','is also','is also'),
]

def rewrite(e):
    # Front the place of birth only for simple, unqualified birthplace statements.
    m = re.fullmatch(r"([A-Z][a-zA-Z '-]+) was born in ([A-Z][a-zA-Z ,'-]+)\.", e)
    if m and not re.search(r'\b(and|to|but|because|when|which|who|where|before|after|as|during|from|while|was|is)\b',e.replace(' was born in ',' ')):
        name, place = m.groups()
        possessive = {'He':'His','She':'Her'}.get(name,name+"'s")
        return 'birth',f"{possessive} birthplace was {place}.",f"{place} was {possessive if name not in ('He','She') else possessive.lower()} birthplace."
    for old,a,b in RULES:
        if ' '+old+' ' not in e: continue
        subj,rest=e[:-1].split(' '+old+' ',1)
        if rest.startswith(('upon ','by ','in Tuvalu','on to ','for by ','to be ')): continue
        if len(subj.split())>5 or ',' in subj or ' and ' in subj: continue
        if old.endswith(' also'):
            verb=old.split()[0]
            if ',' in rest or ' but ' in rest or ' and ' in rest: continue
            return old,f"{subj}, too, {verb} {rest}.",f"{subj} {verb} {rest} as well."
        if b==old:
            if subj not in ('He','She','It','They','We','You'): continue
            v=old.split()[0]
            contraction={'is':"'s",'are':"'re"}.get(v)
            if not contraction or a==old: continue
            return old,e.replace(' '+old+' ',' '+a+' ',1),subj+contraction+' '+old.split(' ',1)[1]+' '+rest+'.'
        return old,e.replace(' '+old+' ',' '+a+' ',1),e.replace(' '+old+' ',' '+b+' ',1)

def stream(split):
    f=next(SOURCE.glob('*-'+split+'.arrow'))
    t=pa.ipc.open_stream(pa.memory_map(str(f))).read_all()
    for i,(e,m) in enumerate(zip(t['english'].to_pylist(),t['meitei_mayek'].to_pylist())):
        e=' '.join(e.split()).replace(' .','.')
        m=' '.join(m.split()).replace(' ꯫','꯫')
        if not (5<=len(e.split())<=13 and re.fullmatch("[A-Z][a-zA-Z ,'-]+[.]",e)
                and re.fullmatch("[ꯀ-ꯪ꯭ ,]+꯫",m) and 0.65<=len(m.split())/len(e.split())<=1.35
                and not re.search(r" (the|of|for|and|with|to|in|on|a|an|from|by|that|at|or|his|its|their|as)\.$",e)
                and not re.search(r"\b(\w+) \1\b",e,re.I)
                and not re.match(r"([A-Z]\w+),? [A-Z]\w+ \1 ",e)): continue
        yield i,e,m


def build():
    old=json.loads((OLD/'cases.json').read_bytes())
    forbidden={canonical(r[k]) for r in old for k in ('input','output')}
    for f in [*CORPUS.glob('*/*.jsonl'), CORPUS/'translation_alignment_review.jsonl']:
        for line in f.read_text('utf8').splitlines():
            row=json.loads(line)
            for k in ('input','output','english','english_gloss'):
                if row.get(k): forbidden.add(canonical(row[k]))
    tok=Tokenizer.from_file(str(OLD/'adapter/tokenizer.json'))
    rng=random.Random(513)
    def make(split,i,e,m):
        key=f'DT/{split}/{i}'
        return dict(old[0], input=e,output=m,id=key,source=key,
            evidence=f'DayanandaThokchom/english-TO-meitei-mayek@{SOURCE.name} {split} row {i} (zero-based), filtered, unreviewed')
    def eligible(e,m):
        return (canonical(e) not in forbidden and canonical(m) not in forbidden
            and len(tok.encode(m,add_special_tokens=False).ids)<45)
    samples=list(stream('test'))
    rng.shuffle(samples)
    samples=[(i,e,m) for i,e,m in samples if eligible(e,m)]
    # Remove test pairs also present anywhere in the provider's training split.
    def quick(x): return re.sub(r"[^a-zꯀ-꯭]","",x.lower())
    wanted={quick(x) for _,e,m in samples for x in (e,m)}
    seen=set()
    t=pa.ipc.open_stream(pa.memory_map(str(next(SOURCE.glob('*-train.arrow'))))).read_all()
    for c in ('english','meitei_mayek'):
        for s in t[c].to_pylist():
            if quick(s) in wanted: seen.add(quick(s))
    # Exclude sentence substrings in archived continued-pretraining text.
    texts=[]
    for f in (CORPUS/'corpus/data').glob('*.parquet'):
        for s in pq.read_table(f,columns=['text'])['text'].to_pylist():
            if len(s)>=10 and re.search('[ꯀ-꯭A-Za-z]',s): texts.append(canonical(s))
    corpus='\n'.join(texts)
    fresh=[]
    for i,e,m in samples:
        if quick(e) in seen or quick(m) in seen or not eligible(e,m): continue
        if canonical(e) in corpus or canonical(m) in corpus: continue
        if not re.search(r'\b(is|are|was|were|has|have|had|can|will|should|must|could|would|did|does|do)\b',e): continue
        fresh.append(dict(make('test',i,e,m),split='fresh100'))
        forbidden.update((canonical(e),canonical(m)))
        if len(fresh)==100: break
    assert len(fresh)==100
    groups=collections.defaultdict(list)
    for i,e,m in stream('train'):
        r=rewrite(e)
        if r and eligible(e,m) and not re.search(r'\b(also|too)\b.*\b(also|too)\b|^(But|And|As|When|If|Because|Although|While|However|In|For|Since|According|On|At|During|After|Before|There)\b',e):
            groups[r[0]].append((i,e,m,*r[1:]))
    for items in groups.values(): rng.shuffle(items)
    train=old[:147]
    used=collections.Counter()
    while len(train)<1500:
        start=len(train)
        for rule,items in groups.items():
            while items:
                i,e,m,a,b=items.pop()
                keys={canonical(s) for s in (e,m,a,b)}
                if len(keys)!=4 or keys & forbidden: continue
                forbidden.update(keys)
                base=make('train',i,e,m)
                train.append(base)
                for n,s in enumerate((a,b),1):
                    train.append(dict(base,id=base['id']+f'/v{n}',input=s,evidence=base['evidence']+f' / English rewrite: {rule}'))
                used[rule]+=1
                break
            if len(train)==1500: break
        if len(train)==start: raise ValueError(len(train))
    cases=train+old[147:]+fresh
    assert len({canonical(r['input']) for r in cases})==1614
    assert set(collections.Counter(canonical(r['output']) for r in train).values())=={3}
    assert not {canonical(r['output']) for r in cases[1508:]} & {canonical(r['output']) for r in train}
    OUT.mkdir(exist_ok=True)
    if (OUT/'inputs.json').exists(): raise FileExistsError('Run exists')
    for name,rows in [('train',train),('fresh100',fresh)]:
        (OUT/(name+'.jsonl')).write_text(''.join(json.dumps({k:v for k,v in r.items() if k!='split'},ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
    (OUT/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf8')
    print(used)
    print(len(train),len(fresh))

if __name__=='__main__':
    build()
