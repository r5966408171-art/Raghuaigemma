import argparse,json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

def documents(folder):
    out=[]
    for p in sorted(Path(folder).rglob("*")):
        if not p.is_file(): continue
        if p.suffix.lower()==".txt": out.append(p.read_text(encoding="utf-8"))
        elif p.suffix.lower()==".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip(): continue
                x=json.loads(line)
                out.append(str(x.get("text",f'User: {x.get("instruction",x.get("prompt",""))}\nAssistant: {x.get("output",x.get("completion",""))}')))
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument("--input-dir",default="data/raw"); p.add_argument("--tokenizer",default="artifacts/tokenizer.json"); p.add_argument("--output-dir",default="artifacts/data"); a=p.parse_args()
    tok=Tokenizer.from_file(a.tokenizer); docs=documents(a.input_dir)
    if not docs: raise SystemExit("No documents found.")
    ids=[]; eos=tok.token_to_id("[EOS]")
    for doc in docs:
        ids.extend(tok.encode(doc).ids)
        if eos is not None: ids.append(eos)
    if len(ids)<4: raise SystemExit("Not enough tokens.")
    arr=np.asarray(ids,dtype=np.uint32); split=max(2,int(len(arr)*0.98)); split=min(split,len(arr)-2)
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    np.save(out/"train.npy",arr[:split]); np.save(out/"val.npy",arr[split:])
    print(f"Encoded {len(arr):,} tokens; train={split:,}; validation={len(arr)-split:,}")

if __name__=="__main__": main()
