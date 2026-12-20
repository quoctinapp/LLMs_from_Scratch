import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from torch.nn.parallel import DistributedDataParallel as DDP

from sam_model import GPT, Muon


def _env(name, default, cast=str):
    v = os.environ.get(name)
    return default if v in (None, "") else cast(v)


_KAGGLE = os.path.isdir("/kaggle/working")
OUT_DIR = _env("OUT_DIR", "/kaggle/working/v2" if _KAGGLE else "./out_v2")
DATA_DIR = _env("DATA_DIR", os.path.join(OUT_DIR, "data"))
CKPT_PATH = os.path.join(OUT_DIR, "ckpt.pt")
BEST_PATH = os.path.join(OUT_DIR, "best_model.pt")
TOKENIZER_PATH = os.path.join(DATA_DIR, "tokenizer.json")

WIKI_DATASET = ("wikimedia/wikipedia", "20231101.vi")
EXTRA_DATASETS = []
LOCAL_DATA_DIRS = []
LOCAL_TEXT_FIELDS = ["text", "content", "noidung"]
USE_WIKIPEDIA = True
MIN_CHARS = 200
TOKENIZER_TRAIN_DOCS = 300_000
VAL_FRACTION = 0.005

VOCAB_SIZE = _env("VOCAB_SIZE", 32_000, int)
BLOCK_SIZE = _env("BLOCK_SIZE", 1024, int)
N_LAYER = _env("N_LAYER", 12, int)
N_HEAD = _env("N_HEAD", 12, int)
N_EMBD = _env("N_EMBD", 768, int)
QK_NORM = True
LOGIT_SOFTCAP = 30.0
DROPOUT = _env("DROPOUT", None, float)

MICRO_BATCH = _env("MICRO_BATCH", 8, int)
GRAD_ACCUM = _env("GRAD_ACCUM", 16, int)
MAX_STEPS = _env("MAX_STEPS", 6_000, int)
WARMUP_STEPS = _env("WARMUP_STEPS", 300, int)
COOLDOWN_FRAC = _env("COOLDOWN_FRAC", 0.25, float)
OPTIMIZER = _env("OPTIMIZER", "muon")
LR = _env("LR", 1e-3, float)
WEIGHT_DECAY = _env("WEIGHT_DECAY", 0.1, float)
GRAD_CLIP = 1.0
EVAL_EVERY = _env("EVAL_EVERY", 500, int)
EVAL_TOKENS = _env("EVAL_TOKENS", 1_048_576, int)
SAVE_EVERY = _env("SAVE_EVERY", 250, int)
LOG_EVERY = 20
MAX_HOURS = _env("MAX_HOURS", 11.3, float)
SESSION_FILE = _env("SESSION_FILE", os.path.join("/kaggle/working" if _KAGGLE else ".", ".session_start"))
SEED = _env("SEED", 1337, int)

SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|user|>", "<|assistant|>", "<|system|>"]
SAMPLE_PROMPTS = ["Việt Nam là", "Hà Nội là thủ đô"]


def model_config(**over):
    cfg = dict(vocab_size=VOCAB_SIZE, block_size=BLOCK_SIZE, n_layer=N_LAYER, n_head=N_HEAD,
               n_embd=N_EMBD, qk_norm=QK_NORM, logit_softcap=LOGIT_SOFTCAP,
               dropout=DROPOUT or 0.0, zero_init_proj=True)
    cfg.update(over)
    return cfg


def iter_texts():
    if USE_WIKIPEDIA:
        ds = load_dataset(*WIKI_DATASET, split="train")
        for row in ds:
            title, text = row.get("title", ""), row["text"]
            yield f"{title}\n\n{text}" if title else text
    for name, cfg, field in EXTRA_DATASETS:
        for row in load_dataset(name, cfg, split="train"):
            yield row[field]
    for folder in LOCAL_DATA_DIRS:
        yield from iter_local(folder)


def _text_from_obj(obj):
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        for k in LOCAL_TEXT_FIELDS:
            if isinstance(obj.get(k), str):
                return obj[k]
        if "message" in obj and "response" in obj:
            return f"{obj['message']}\n{obj['response']}"
    return None


def iter_local(folder):
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            path = os.path.join(root, fn)
            ext = fn.lower().rsplit(".", 1)[-1]
            try:
                if ext == "txt":
                    with open(path, encoding="utf-8", errors="ignore") as f:
                        yield f.read()
                elif ext == "jsonl":
                    with open(path, encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            if line.strip():
                                t = _text_from_obj(json.loads(line))
                                if t:
                                    yield t
                elif ext == "json":
                    with open(path, encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, dict):
                        data = next((v for v in data.values() if isinstance(v, list)), [data])
                    for obj in data:
                        t = _text_from_obj(obj)
                        if t:
                            yield t
            except Exception as e:
                print(f"Bỏ qua {path}: {e}")


def clean(text):
    text = text.replace("\r", "")
    lines = [ln.strip() for ln in text.split("\n")]
    text = "\n".join(ln for ln in lines if ln)
    return text if len(text) > MIN_CHARS else None


def prepare():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Đang tải và làm sạch dữ liệu...")
    texts = [t for t in (clean(x) for x in iter_texts()) if t]
    print(f"Số văn bản: {len(texts):,}")

    rng = np.random.default_rng(SEED)
    rng.shuffle(texts)

    print("Đang train tokenizer BPE...")
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts[:TOKENIZER_TRAIN_DOCS], trainer=trainer)
    tok.save(TOKENIZER_PATH)
    eot = tok.token_to_id("<|endoftext|>")

    n_val = max(1, int(len(texts) * VAL_FRACTION))
    splits = {"val": texts[:n_val], "train": texts[n_val:]}
    for split, docs in splits.items():
        path = os.path.join(DATA_DIR, f"{split}.bin")
        print(f"Đang mã hóa {split} ({len(docs):,} văn bản)...")
        total = 0
        with open(path, "wb") as f:
            for i in range(0, len(docs), 2000):
                encs = tok.encode_batch(docs[i:i + 2000])
                ids = []
                for e in encs:
                    ids.extend(e.ids)
                    ids.append(eot)
                arr = np.array(ids, dtype=np.uint16)
                arr.tofile(f)
                total += len(arr)
        print(f"{split}: {total:,} token -> {path}")
    print("Xong bước chuẩn bị.")


class EpochLoader:

    def __init__(self, path, T, seed=SEED):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.T, self.seed = T, seed
        self.n_chunks = len(self.data) // T - 1
        assert self.n_chunks > 0, f"{path} quá ngắn"
        self._perm = {}

    def _epoch(self, e):
        if e not in self._perm:
            rng = np.random.default_rng(self.seed + 7919 * e)
            self._perm = {e: (rng.permutation(self.n_chunks), int(rng.integers(0, self.T)))}
        return self._perm[e]

    def get(self, first, B, device):
        xs, ys = [], []
        for g in range(first, first + B):
            e, r = divmod(g, self.n_chunks)
            perm, shift = self._epoch(e)
            s = shift + int(perm[r]) * self.T
            chunk = torch.from_numpy(self.data[s:s + self.T + 1].astype(np.int64))
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        x, y = torch.stack(xs), torch.stack(ys)
        if "cuda" in str(device):
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)


def lr_mult(step, max_steps):
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    start = int(max_steps * (1 - COOLDOWN_FRAC))
    if step < start:
        return 1.0
    p = min(1.0, (step - start) / max(1, max_steps - start))
    return max(0.0, 1 - math.sqrt(p))


def build_optimizers(model, fused):
    for n, p in model.named_parameters():
        if n.endswith("attn.qkv.weight"):
            p._muon_split = 3
    adam_decay, adam_nodecay, muon = [], [], []
    for n, p in model.named_parameters():
        if p.dim() < 2:
            adam_nodecay.append(p)
        elif OPTIMIZER == "muon" and n.startswith("blocks."):
            muon.append(p)
        else:
            adam_decay.append(p)
    opts = [torch.optim.AdamW(
        [{"params": adam_decay, "weight_decay": WEIGHT_DECAY}, {"params": adam_nodecay, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95), eps=1e-8, fused=fused)]
    if muon:
        ns_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) \
            else torch.float32
        opts.append(Muon(muon, lr=LR, momentum=0.95, weight_decay=WEIGHT_DECAY, ns_dtype=ns_dtype))
    return opts


def train(resume=True):
    global GRAD_ACCUM, DROPOUT
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
        device = f"cuda:{local}"
        torch.cuda.set_device(device)
    else:
        rank, world, local = 0, 1, 0
        device = "cuda" if torch.cuda.is_available() else "cpu"
    master = rank == 0
    torch.manual_seed(SEED + rank)
    os.makedirs(OUT_DIR, exist_ok=True)
    GRAD_ACCUM = max(1, GRAD_ACCUM // world)
    seqs_per_step = MICRO_BATCH * GRAD_ACCUM * world
    tok_per_step = seqs_per_step * BLOCK_SIZE

    use_amp = "cuda" in device
    use_bf16 = use_amp and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    ctx = torch.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not use_bf16)

    loader = EpochLoader(os.path.join(DATA_DIR, "train.bin"), BLOCK_SIZE)
    train_tokens = loader.n_chunks * BLOCK_SIZE

    ck = None
    if resume and os.environ.get("FRESH") != "1" and os.path.exists(CKPT_PATH):
        ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    max_steps = MAX_STEPS
    if ck is not None:
        cfg = ck["config"]
        if "MAX_STEPS" not in os.environ:
            max_steps = ck.get("max_steps", max_steps)
    else:
        epochs_planned = max_steps * tok_per_step / train_tokens
        if DROPOUT is None:
            DROPOUT = 0.1 if epochs_planned > 4 else 0.0
        cfg = model_config(dropout=DROPOUT)
    model = GPT(cfg).to(device)
    opts = build_optimizers(model, fused=use_amp)

    step, seen, best_val, train_ema = 0, 0, float("inf"), None
    if ck is not None:
        model.load_state_dict(ck["model"])
        for o, s in zip(opts, ck["opts"]):
            o.load_state_dict(s)
        if scaler.is_enabled() and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step, seen = ck["step"], ck["seen"]
        best_val, train_ema = ck.get("best_val", best_val), ck.get("train_ema")
        if master:
            print(f"Tiếp tục từ bước {step} (đã học {seen * BLOCK_SIZE / 1e6:,.0f}M token)")
        if step >= int(max_steps * (1 - COOLDOWN_FRAC)) and max_steps != ck.get("max_steps", max_steps) and master:
            print("Chú ý: đã vào giai đoạn giảm LR, đổi MAX_STEPS lúc này làm lịch học bị gãy.")
        del ck

    if master:
        n = sum(p.numel() for p in model.parameters())
        print(f"Số tham số: {n / 1e6:.1f}M | GPU: {world} | token/bước: {tok_per_step:,} | "
              f"train.bin: {train_tokens / 1e6:,.0f}M token")
        print(f"Kế hoạch: {max_steps:,} bước ≈ {max_steps * tok_per_step / 1e9:.2f} tỷ token ≈ "
              f"{max_steps * tok_per_step / train_tokens:.1f} epoch | dropout {cfg['dropout']} | "
              f"tối ưu: {OPTIMIZER} | LR {LR:g} | giảm LR từ bước {int(max_steps * (1 - COOLDOWN_FRAC)):,}")

    raw = model
    runner = model
    compiled = use_amp and os.environ.get("COMPILE", "1") == "1"
    if compiled:
        runner = torch.compile(model)
    if ddp:
        runner = DDP(runner, device_ids=[local])
    if master:
        print(f"Kiểu số: {'bf16' if use_bf16 else ('fp16' if use_amp else 'fp32')} | grad_accum: {GRAD_ACCUM}"
              f" | torch.compile: {'bật' if compiled else 'tắt'}")

    val = np.memmap(os.path.join(DATA_DIR, "val.bin"), dtype=np.uint16, mode="r")
    n_val = max(1, min(EVAL_TOKENS, len(val) - 1) // BLOCK_SIZE)
    if n_val >= MICRO_BATCH * world:
        n_val -= n_val % (MICRO_BATCH * world)
    val_starts = np.arange(n_val) * BLOCK_SIZE
    my_val = val_starts[rank::world]

    @torch.no_grad()
    def evaluate():
        runner.eval()
        tot = torch.zeros(2, device=device)
        for i in range(0, len(my_val), MICRO_BATCH):
            ss = my_val[i:i + MICRO_BATCH]
            arr = np.stack([val[s:s + BLOCK_SIZE + 1].astype(np.int64) for s in ss])
            t = torch.from_numpy(arr).to(device)
            with ctx:
                _, loss = runner(t[:, :-1], t[:, 1:])
            tot[0] += loss.float() * len(ss)
            tot[1] += len(ss)
        if ddp:
            dist.all_reduce(tot)
        runner.train()
        return (tot[0] / tot[1]).item()

    def save(tag=""):
        if not master:
            return
        state = {"model": raw.state_dict(), "opts": [o.state_dict() for o in opts],
                 "scaler": scaler.state_dict(), "step": step, "seen": seen, "best_val": best_val,
                 "train_ema": train_ema, "max_steps": max_steps, "config": raw.cfg, "version": 2}
        tmp = CKPT_PATH + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, CKPT_PATH)
        print(f"Đã lưu checkpoint bước {step} {tag}")

    def sample():
        if not master:
            return
        try:
            tok = Tokenizer.from_file(TOKENIZER_PATH)
        except Exception:
            return
        for prompt in SAMPLE_PROMPTS:
            out = raw.generate(torch.tensor([tok.encode(prompt).ids], device=device), max_new=60,
                               temperature=0.8, top_k=50, rep_penalty=1.3, no_repeat_ngram=3)
            print("  >>", tok.decode(out[0].tolist()).replace("\n", " "))
        raw.train()

    t0 = time.time()
    t_start = t0
    try:
        s = float(open(SESSION_FILE).read().strip())
        if 0 < t0 - s < 12 * 3600:
            t_start = s
    except Exception:
        pass
    if master:
        print(f"Đã dùng {(t0 - t_start) / 3600:.2f} giờ của phiên, sẽ tự dừng ở {MAX_HOURS} giờ")

    def next_batch():
        nonlocal seen
        b = loader.get(seen + rank * MICRO_BATCH, MICRO_BATCH, device)
        seen += MICRO_BATCH * world
        return b

    def train_step(x, y):
        loss_sum = 0.0
        for micro in range(GRAD_ACCUM):
            sync = (not ddp) or micro == GRAD_ACCUM - 1
            cm = nullcontext() if sync else runner.no_sync()
            with cm, ctx:
                _, loss = runner(x, y)
                loss = loss / GRAD_ACCUM
            x, y = next_batch()
            scaler.scale(loss).backward()
            loss_sum += loss.detach().float()
        return loss_sum, x, y

    x, y = next_batch()
    rate_t, rate_step, first = time.time(), step, True
    win_loss, recent = torch.zeros((), device=device), []
    while step < max_steps:
        m = lr_mult(step, max_steps)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = LR * m
                if "momentum" in g:
                    g["momentum"] = 0.85 + 0.10 * min(1.0, step / 300)

        if step % EVAL_EVERY == 0 and step > 0:
            vl = evaluate()
            if master:
                tr = f"{train_ema:.3f}" if train_ema is not None else "?"
                print(f"[eval] bước {step}: train (~100 bước gần nhất) {tr} | val {vl:.3f} | ppl {math.exp(vl):.1f}")
                sample()
            if vl < best_val:
                best_val = vl
                if master:
                    torch.save({"model": raw.state_dict(), "config": raw.cfg, "step": step, "val": vl},
                               BEST_PATH)

        snap = (seen, x, y)
        try:
            loss_sum, x, y = train_step(x, y)
        except Exception as e:
            if not (compiled and first):
                raise
            if master:
                print(f"torch.compile lỗi ({type(e).__name__}: {str(e)[:200]}), chuyển sang chạy không biên dịch")
            compiled = False
            for o in opts:
                o.zero_grad(set_to_none=True)
            runner = DDP(raw, device_ids=[local]) if ddp else raw
            seen, x, y = snap
            loss_sum, x, y = train_step(x, y)
        first = False

        for o in opts:
            scaler.unscale_(o)
        torch.nn.utils.clip_grad_norm_(raw.parameters(), GRAD_CLIP)
        for o in opts:
            scaler.step(o)
        scaler.update()
        for o in opts:
            o.zero_grad(set_to_none=True)
        step += 1
        win_loss += loss_sum

        if step % LOG_EVERY == 0 or step == max_steps:
            t = win_loss / max(1, step - rate_step)
            if ddp:
                dist.all_reduce(t, op=dist.ReduceOp.AVG)
            lv = t.item()
            win_loss = torch.zeros((), device=device)
            if math.isfinite(lv):
                recent = (recent + [lv])[-5:]
                train_ema = sum(recent) / len(recent)
            if master:
                dt = time.time() - rate_t
                tps = tok_per_step * (step - rate_step) / max(dt, 1e-9)
                eta = (max_steps - step) * tok_per_step / max(tps, 1) / 3600
                print(f"bước {step} | loss {lv:.3f} | lr {LR * lr_mult(step, max_steps):.2e} | "
                      f"{tps:,.0f} token/s | epoch {seen * BLOCK_SIZE / train_tokens:.2f} | còn ~{eta:.1f} giờ")
            rate_t, rate_step = time.time(), step

        if step % SAVE_EVERY == 0:
            save()

        out_of_time = (time.time() - t_start) / 3600 > MAX_HOURS
        if ddp:
            flag = torch.tensor(int(out_of_time), device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            out_of_time = bool(flag.item())
        if out_of_time:
            save("(hết thời gian phiên, chạy lại ô train để tiếp tục)")
            break

    if step >= max_steps:
        vl = evaluate()
        if master:
            print(f"[eval cuối] bước {step}: val {vl:.3f} | ppl {math.exp(vl):.1f}")
        if vl < best_val:
            best_val = vl
            if master:
                torch.save({"model": raw.state_dict(), "config": raw.cfg, "step": step, "val": vl}, BEST_PATH)
        save("(hoàn tất)")
        if master:
            print(f"Val tốt nhất: {best_val:.3f} -> {BEST_PATH}")
            sample()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="tải dữ liệu, train tokenizer, mã hóa")
    ap.add_argument("--resume", action="store_true", help="(giữ cho tương thích; bản 2 luôn tự chạy tiếp)")
    args, _ = ap.parse_known_args()
    if args.prepare:
        prepare()
    else:
        train(resume=True)
