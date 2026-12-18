import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from raghugpt.model import RaghuGPT,count_parameters

def batch(data,n,ctx,device):
    if len(data)<ctx+2: raise ValueError(f"Need at least {ctx+2} tokens; found {len(data)}. Add data or reduce context_length.")
    starts=torch.randint(0,len(data)-ctx-1,(n,)).tolist()
    x=torch.stack([torch.tensor(np.asarray(data[i:i+ctx],dtype=np.int64)) for i in starts]).to(device)
    y=torch.stack([torch.tensor(np.asarray(data[i+1:i+ctx+1],dtype=np.int64)) for i in starts]).to(device)
    return x,y

def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/10m.json"); p.add_argument("--max-steps",type=int); p.add_argument("--device",default="cpu"); a=p.parse_args()
    c=json.loads(Path(a.config).read_text())
    if a.max_steps is not None: c["max_steps"]=a.max_steps
    random.seed(c["seed"]); np.random.seed(c["seed"]); torch.manual_seed(c["seed"]); torch.set_num_threads(4)
    device=torch.device(a.device); tr=np.load("artifacts/data/train.npy",mmap_mode="r"); va=np.load("artifacts/data/val.npy",mmap_mode="r")
    model=RaghuGPT(c).to(device); print(f"RaghuGPT-1 trainable parameters: {count_parameters(model):,} ({count_parameters(model)/1e6:.2f}M)")
    opt=torch.optim.AdamW(model.parameters(),lr=c["learning_rate"],weight_decay=c["weight_decay"]); best=float("inf"); Path("checkpoints").mkdir(exist_ok=True)
    for step in range(1,c["max_steps"]+1):
        model.train(); x,y=batch(tr,c["batch_size"],c["context_length"],device); _,loss=model(x,y)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),c["grad_clip"])
        lr=c["learning_rate"]*min(1.0,step/max(1,c["warmup_steps"]))
        for g in opt.param_groups: g["lr"]=lr
        opt.step()
        if step==1 or step%c["eval_interval"]==0 or step==c["max_steps"]:
            model.eval()
            with torch.no_grad():
                vals=[model(*batch(va,c["batch_size"],c["context_length"],device))[1].item() for _ in range(c["eval_batches"])]
            v=sum(vals)/len(vals); print(f"step {step}/{c['max_steps']} train_loss={loss.item():.4f} val_loss={v:.4f}",flush=True)
            state={"model":model.state_dict(),"config":c,"step":step,"val_loss":v}
            torch.save(state,"checkpoints/latest.pt")
            if v<best: best=v; torch.save(state,"checkpoints/best.pt")
    print("Training finished. Weights were learned only from the supplied dataset.")

if __name__=="__main__": main()
