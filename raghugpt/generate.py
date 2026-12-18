import argparse,torch
from tokenizers import Tokenizer
from raghugpt.model import RaghuGPT

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",default="checkpoints/latest.pt"); p.add_argument("--tokenizer",default="artifacts/tokenizer.json"); p.add_argument("--prompt",default="ନମସ୍କାର"); p.add_argument("--max-new-tokens",type=int,default=80); a=p.parse_args()
    device="cuda" if torch.cuda.is_available() else "cpu"; ck=torch.load(a.checkpoint,map_location=device,weights_only=False)
    tok=Tokenizer.from_file(a.tokenizer); model=RaghuGPT(ck["config"]).to(device); model.load_state_dict(ck["model"]); model.eval()
    ids=tok.encode(a.prompt).ids or [tok.token_to_id("[BOS]") or 0]
    out=model.generate(torch.tensor([ids],dtype=torch.long,device=device),a.max_new_tokens)
    print(tok.decode(out[0].tolist(),skip_special_tokens=True))

if __name__=="__main__": main()
