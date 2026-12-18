import argparse,json
from pathlib import Path
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders

def collect(folder):
    docs=[]
    for p in sorted(Path(folder).rglob("*")):
        if not p.is_file(): continue
        if p.suffix.lower()==".txt": docs.append(p.read_text(encoding="utf-8"))
        elif p.suffix.lower()==".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip(): continue
                x=json.loads(line)
                docs.append(str(x.get("text",f'User: {x.get("instruction",x.get("prompt",""))}\nAssistant: {x.get("output",x.get("completion",""))}')))
    return docs

def main():
    a=argparse.ArgumentParser(); a.add_argument("--input-dir",default="data/raw"); a.add_argument("--output",default="artifacts/tokenizer.json"); a.add_argument("--vocab-size",type=int,default=16000); x=a.parse_args()
    docs=collect(x.input_dir)
    if not docs: raise SystemExit("No .txt/.jsonl training files found.")
    tok=Tokenizer(models.BPE(unk_token="[UNK]")); tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=x.vocab_size,min_frequency=2,special_tokens=["[PAD]","[UNK]","[BOS]","[EOS]"],initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(docs,trainer); out=Path(x.output); out.parent.mkdir(parents=True,exist_ok=True); tok.save(str(out))
    print(f"Tokenizer saved: {out}; actual vocabulary: {tok.get_vocab_size()}")

if __name__=="__main__": main()
