import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads=c["n_heads"]; self.dim=c["d_model"]//self.heads
        self.qkv=nn.Linear(c["d_model"],3*c["d_model"],bias=False)
        self.proj=nn.Linear(c["d_model"],c["d_model"],bias=False)
        self.dropout=c.get("dropout",0.0)
    def forward(self,x):
        b,t,w=x.shape
        q,k,v=self.qkv(x).view(b,t,3,self.heads,self.dim).unbind(2)
        q,k,v=(z.transpose(1,2) for z in (q,k,v))
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1,2).contiguous().view(b,t,w))

class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); d=c["d_model"]
        self.ln1=nn.LayerNorm(d); self.attn=CausalSelfAttention(c); self.ln2=nn.LayerNorm(d)
        self.mlp=nn.Sequential(nn.Linear(d,c["ffn_dim"]),nn.GELU(),nn.Linear(c["ffn_dim"],d),nn.Dropout(c.get("dropout",0.0)))
    def forward(self,x):
        x=x+self.attn(self.ln1(x)); return x+self.mlp(self.ln2(x))

class RaghuGPT(nn.Module):
    def __init__(self,c):
        super().__init__(); self.config=c
        self.token_embedding=nn.Embedding(c["vocab_size"],c["d_model"])
        self.position_embedding=nn.Embedding(c["context_length"],c["d_model"])
        self.blocks=nn.ModuleList([Block(c) for _ in range(c["n_layers"])])
        self.norm=nn.LayerNorm(c["d_model"]); self.lm_head=nn.Linear(c["d_model"],c["vocab_size"],bias=False)
        self.lm_head.weight=self.token_embedding.weight
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,0.0,0.02)
            if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def forward(self,ids,targets=None):
        b,t=ids.shape
        if t>self.config["context_length"]: raise ValueError("Input exceeds context_length")
        pos=torch.arange(t,device=ids.device)
        x=self.token_embedding(ids)+self.position_embedding(pos)[None,:,:]
        for block in self.blocks: x=block(x)
        logits=self.lm_head(self.norm(x)); loss=None
        if targets is not None: loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1))
        return logits,loss
    @torch.no_grad()
    def generate(self,ids,max_new_tokens=80,temperature=0.8,top_k=40):
        self.eval()
        for _ in range(max_new_tokens):
            logits,_=self(ids[:,-self.config["context_length"]:])
            logits=logits[:,-1,:]/max(temperature,1e-5)
            if top_k:
                vals,_=torch.topk(logits,min(top_k,logits.size(-1)))
                logits[logits<vals[:,-1,None]]=-float("inf")
            ids=torch.cat([ids,torch.multinomial(F.softmax(logits,dim=-1),1)],dim=1)
        return ids

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
