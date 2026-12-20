import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import nullcontext

VOCAB_SIZE = 32_000
BLOCK_SIZE = 1024
N_LAYER = 12
N_HEAD = 12
N_EMBD = 768
QK_NORM = True
LOGIT_SOFTCAP = 30.0
DROPOUT = 0.0

def model_config(**over):
    cfg = dict(
        vocab_size=VOCAB_SIZE, block_size=BLOCK_SIZE, n_layer=N_LAYER, n_head=N_HEAD,
        n_embd=N_EMBD, qk_norm=QK_NORM, logit_softcap=LOGIT_SOFTCAP,
        dropout=DROPOUT, zero_init_proj=True
    )
    
    cfg.update(over)
    return cfg

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_f = x.float()
        x_f = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)

        return x_f.type_as(x) * self.weight

def rope_cache(seq_len, head_dim, base=10000.0, device=None):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)

    return freqs.cos(), freqs.sin()

def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)

    return out.flatten(-2).type_as(x)

class KVCache:
    def __init__(self, cfg, batch, max_len, device, dtype=torch.float32):
        hd = cfg["n_embd"] // cfg["n_head"]
        shape = (batch, cfg["n_head"], max_len, hd)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg["n_layer"])]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg["n_layer"])]
        self.max_len = max_len
        self.pos = 0

    def reset(self):
        self.pos = 0

class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C = cfg["n_embd"]
        self.n_head, self.head_dim = cfg["n_head"], C // cfg["n_head"]
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.proj = nn.Linear(C, C, bias=False)
        self.qk_norm = cfg["qk_norm"]
        if self.qk_norm:
            self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)

        self.dropout = cfg["dropout"]

    def forward(self, x, cos, sin, cache=None, layer=0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        q, k = apply_rope(q.transpose(1, 2), cos, sin), apply_rope(k.transpose(1, 2), cos, sin)
        mask, causal = None, True
        if cache is not None:
            p = cache.pos
            cache.k[layer][:, :, p:p + T] = k
            cache.v[layer][:, :, p:p + T] = v
            k, v = cache.k[layer][:, :, :p + T], cache.v[layer][:, :, :p + T]
            if T == 1:
                causal = False
            elif p > 0:
                causal = False
                mask = torch.ones(T, p + T, dtype=torch.bool, device=x.device).tril(diagonal=p)
            k, v = k.to(q.dtype), v.to(q.dtype)
        
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal,
            dropout_p=self.dropout if self.training else 0.0,
        )

        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))

class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C = cfg["n_embd"]
        hidden = int(8 * C / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.w1 = nn.Linear(C, hidden, bias=False)
        self.w3 = nn.Linear(C, hidden, bias=False)
        self.w2 = nn.Linear(hidden, C, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1, self.attn = RMSNorm(cfg["n_embd"]), Attention(cfg)
        self.n2, self.mlp = RMSNorm(cfg["n_embd"]), MLP(cfg)
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, x, cos, sin, cache=None, layer=0):
        x = x + self.drop(self.attn(self.n1(x), cos, sin, cache, layer))
        return x + self.drop(self.mlp(self.n2(x)))

class GPT(nn.Module):
    def __init__(self, cfg=None, **over):
        super().__init__()
        cfg = dict(cfg or model_config())
        cfg.update(over)
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["n_embd"])
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg["n_layer"]))
        self.norm = RMSNorm(cfg["n_embd"])
        self.head = nn.Linear(cfg["n_embd"], cfg["vocab_size"], bias=False)
        self.head.weight = self.tok_emb.weight
        cos, sin = rope_cache(cfg["block_size"], cfg["n_embd"] // cfg["n_head"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("w2.weight"):
                if cfg.get("zero_init_proj"):
                    nn.init.zeros_(p)
                else:
                    nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg["n_layer"]))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None, cache=None, last_only=False):
        T = idx.size(1)
        pos = cache.pos if cache is not None else 0
        assert pos + T <= self.cfg["block_size"], "vượt quá độ dài ngữ cảnh"
        cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]
        x = self.tok_emb(idx)
        for i, b in enumerate(self.blocks):
            x = b(x, cos, sin, cache, i)
        if cache is not None:
            cache.pos += T
        x = self.norm(x)
        if last_only:
            x = x[:, -1:]
        logits = self.head(x).float()
        cap = self.cfg.get("logit_softcap")
        if cap:
            logits = cap * torch.tanh(logits / cap)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    def new_cache(self, batch=1, max_len=None):
        p = self.tok_emb.weight
        return KVCache(self.cfg, batch, max_len or self.cfg["block_size"], p.device, p.dtype)

    @torch.no_grad()
    def generate(self, idx, max_new=100, temperature=0.8, top_k=50, top_p=1.0,
                 rep_penalty=1.0, no_repeat_ngram=0, stop_ids=()):
        assert idx.size(0) == 1, "generate chỉ hỗ trợ batch 1"
        new = list(stream_tokens(self, idx[0].tolist(), max_new, temperature, top_k, top_p,
                                 rep_penalty, no_repeat_ngram, stop_ids))
        if not new:
            return idx
        return torch.cat([idx, torch.tensor([new], device=idx.device, dtype=idx.dtype)], dim=1)

def pick_token(logits, prev, temperature=0.8, top_k=50, top_p=1.0, rep_penalty=1.0, no_repeat_ngram=0):
    logits = logits.float().clone()
    if rep_penalty != 1.0 and prev:
        ids = torch.tensor(sorted(set(prev)), device=logits.device)
        v = logits[ids]
        logits[ids] = torch.where(v > 0, v / rep_penalty, v * rep_penalty)

    n = no_repeat_ngram
    if n and len(prev) >= n - 1:
        tail = tuple(prev[-(n - 1):]) if n > 1 else ()
        for i in range(len(prev) - n + 1):
            if tuple(prev[i:i + n - 1]) == tail:
                logits[prev[i + n - 1]] = -float("inf")
    if temperature <= 0:
        return int(logits.argmax())
    
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < kth] = -float("inf")
    probs = F.softmax(logits, -1)

    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        sp[torch.cumsum(sp, 0) - sp > top_p] = 0
        probs = torch.zeros_like(probs).scatter_(0, si, sp)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1))

@torch.no_grad()
def stream_tokens(model, prompt_ids, max_new=100, temperature=0.8, top_k=50, top_p=1.0,
                  rep_penalty=1.0, no_repeat_ngram=0, stop_ids=(), ctx=None):
    was_training = model.training
    model.eval()
    ctx = ctx or nullcontext()
    bs = model.cfg["block_size"]
    device = model.tok_emb.weight.device
    stop = set(stop_ids)
    ids = list(prompt_ids)[-(bs - 1):] or [0]
    cache = model.new_cache(1, bs)
    with ctx:
        logits, _ = model(torch.tensor([ids], device=device), cache=cache, last_only=True)
    out = []
    try:
        for _ in range(max_new):
            nxt = pick_token(logits[0, -1], out, temperature, top_k, top_p, rep_penalty, no_repeat_ngram)
            if nxt in stop:
                break
            out.append(nxt)
            yield nxt
            ids.append(nxt)
            if cache.pos >= bs:
                ids = ids[-(bs // 2):]
                cache.reset()
                with ctx:
                    logits, _ = model(torch.tensor([ids], device=device), cache=cache, last_only=True)
            else:
                with ctx:
                    logits, _ = model(torch.tensor([[nxt]], device=device), cache=cache, last_only=True)
    finally:
        model.train(was_training)

def infer_config(sd, default=None):
    cfg = dict(default or model_config())
    vocab, C = sd["tok_emb.weight"].shape
    n_layer = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    qk = any(k.endswith("attn.q_norm.weight") for k in sd)
    hd = sd["blocks.0.attn.q_norm.weight"].numel() if qk else 64
    cfg.update(vocab_size=vocab, n_embd=C, n_layer=n_layer, n_head=C // hd, qk_norm=qk)
    if not qk:
        cfg.update(logit_softcap=None, zero_init_proj=False)

    return cfg

def clean_state_dict(obj):
    sd = obj["model"] if isinstance(obj, dict) and isinstance(obj.get("model"), dict) else obj
    out = {}
    for k, v in sd.items():
        for pre in ("_orig_mod.", "module."):
            if k.startswith(pre):
                k = k[len(pre):]
        out[k] = v
    return out

def load_gpt(path, device="cpu", **over):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    sd = clean_state_dict(obj)
    cfg = obj.get("config") if isinstance(obj, dict) else None
    if not (isinstance(cfg, dict) and "n_embd" in cfg and "qk_norm" in cfg):
        base = model_config()
        cfg = infer_config(sd, base)
        if isinstance(cfg_v1 := (obj.get("config") if isinstance(obj, dict) else None), dict):
            cfg.update(block_size=cfg_v1.get("BLOCK_SIZE", cfg["block_size"]),
                       n_head=cfg_v1.get("N_HEAD", cfg["n_head"]))
    cfg = dict(cfg, **over)
    model = GPT(cfg)
    model.load_state_dict(sd)
    return model.to(device)

def newton_schulz(G, steps=5, dtype=torch.float32):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(dtype)
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tr:
        X = X.mT
    return X

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.0, nesterov=True, ns_steps=5,
                 ns_dtype=torch.float32):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                                      nesterov=nesterov, ns_steps=ns_steps))
        self.ns_dtype = ns_dtype

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p.grad)
                buf = st["buf"]
                buf.lerp_(p.grad, 1 - g["momentum"])
                u = p.grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf
                split = getattr(p, "_muon_split", 1)
                if split > 1:
                    u = newton_schulz(u.view(split, -1, u.size(-1)), g["ns_steps"], self.ns_dtype)
                    u = u.view_as(p)
                    rows = p.size(0) // split
                else:
                    u = newton_schulz(u, g["ns_steps"], self.ns_dtype)
                    rows = p.size(0)
                scale = 0.2 * math.sqrt(max(rows, p.size(1)))
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(u.to(p.dtype), alpha=-g["lr"] * scale)