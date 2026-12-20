import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel as DDP

from sam_model import GPT, Muon


def _env(name, default, cast=str):
    v = os.environ.get(name)
    return default if v in (None, "") else cast(v)


OUT_DIR = _env("OUT_DIR", "./out_v3")
DATA_DIR = _env("DATA_DIR", os.path.join(OUT_DIR, "data"))
WIKI_DIR = _env("WIKI_DIR", DATA_DIR)
WIKI_REPEAT = _env("WIKI_REPEAT", 2, int)
CKPT_PATH = os.path.join(OUT_DIR, "ckpt.pt")
BEST_PATH = os.path.join(OUT_DIR, "best_model.pt")
TOKENIZER_PATH = _env("TOKENIZER", next((p for p in (os.path.join(DATA_DIR, "tokenizer.json"),
                                                      os.path.join(WIKI_DIR, "tokenizer.json"))
                                         if os.path.exists(p)), os.path.join(DATA_DIR, "tokenizer.json")))

VOCAB_SIZE = _env("VOCAB_SIZE", 32_000, int)
BLOCK_SIZE = _env("BLOCK_SIZE", 1024, int)
N_LAYER = _env("N_LAYER", 18, int)
N_HEAD = _env("N_HEAD", 16, int)
N_EMBD = _env("N_EMBD", 1024, int)
QK_NORM = True
LOGIT_SOFTCAP = 30.0
DROPOUT = _env("DROPOUT", None, float)

MICRO_BATCH = _env("MICRO_BATCH", 16, int)
GRAD_ACCUM = _env("GRAD_ACCUM", 16, int)
EPOCHS = _env("EPOCHS", 1.0, float)
MAX_STEPS = _env("MAX_STEPS", None, int)
WARMUP_STEPS = _env("WARMUP_STEPS", 500, int)
COOLDOWN_FRAC = _env("COOLDOWN_FRAC", 0.25, float)
OPTIMIZER = _env("OPTIMIZER", "muon")
LR = _env("LR", 1e-3, float)
WEIGHT_DECAY = _env("WEIGHT_DECAY", 0.1, float)
GRAD_CLIP = 1.0
EVAL_EVERY = _env("EVAL_EVERY", 1000, int)
EVAL_TOKENS = _env("EVAL_TOKENS", 1_048_576, int)
SAVE_EVERY = _env("SAVE_EVERY", 500, int)
LOG_EVERY = 20
MAX_HOURS = _env("MAX_HOURS", 11.3, float)
SESSION_FILE = _env("SESSION_FILE", "./.session_start")
SEED = _env("SEED", 1337, int)

SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|user|>", "<|assistant|>", "<|system|>"]
SAMPLE_PROMPTS = ["Việt Nam là", "Hà Nội là thủ đô"]


def model_config(**over):
    cfg = dict(vocab_size=VOCAB_SIZE, block_size=BLOCK_SIZE, n_layer=N_LAYER, n_head=N_HEAD,
               n_embd=N_EMBD, qk_norm=QK_NORM, logit_softcap=LOGIT_SOFTCAP,
               dropout=DROPOUT or 0.0, zero_init_proj=True)
    cfg.update(over)
    return cfg


def train_files():
    out = []
    man = os.path.join(DATA_DIR, "manifest.json")
    if os.path.exists(man):
        with open(man) as f:
            m = json.load(f)
        for x in m["train"]:
            p = os.path.join(DATA_DIR, x["file"])
            assert os.path.exists(p), f"Thiếu {p} (manifest có ghi)"
            out.append((p, 1))
    wiki = os.path.join(WIKI_DIR, "train.bin")
    if os.path.exists(wiki) and WIKI_REPEAT > 0:
        out.append((wiki, WIKI_REPEAT))
    assert out, f"Không thấy dữ liệu: cần {man} hoặc {wiki}"
    return out


def val_sets():
    sets = {}
    wiki = os.path.join(WIKI_DIR, "val.bin")
    if os.path.exists(wiki):
        sets["wiki"] = np.array(np.memmap(wiki, dtype=np.uint16, mode="r")[:EVAL_TOKENS + 1])
    man = os.path.join(DATA_DIR, "manifest.json")
    if os.path.exists(man):
        with open(man) as f:
            m = json.load(f)
        by_src = {}
        for x in m.get("val", []):
            by_src.setdefault(x["source"], []).append(os.path.join(DATA_DIR, x["file"]))
        parts = []
        for src, files in by_src.items():
            a = np.concatenate([np.fromfile(p, dtype=np.uint16) for p in files])
            parts.append(a[:EVAL_TOKENS])
        if parts:
            sets["web"] = np.concatenate(parts)
    return {k: v for k, v in sets.items() if len(v) > BLOCK_SIZE + 1}


class EpochLoader:

    def __init__(self, files, T, seed=SEED):
        self.T, self.seed = T, seed
        self.data, counts = [], []
        for path, rep in files:
            d = np.memmap(path, dtype=np.uint16, mode="r")
            n = len(d) // T - 1
            if n <= 0:
                continue
            for _ in range(rep):
                self.data.append(d)
                counts.append(n)
        assert counts, "dữ liệu quá ngắn"
        self.counts = np.array(counts, dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)])
        self.n_chunks = int(self.offsets[-1])
        self.unique_tokens = sum(len(np.memmap(p, dtype=np.uint16, mode="r")) for p, _ in files)
        self._perm = {}

    def _epoch(self, e):
        if e not in self._perm:
            rng = np.random.default_rng(self.seed + 7919 * e)
            self._perm = {e: (rng.permutation(self.n_chunks), rng.integers(0, self.T, size=len(self.counts)))}
        return self._perm[e]

    def get(self, first, B, device):
        xs, ys = [], []
        for g in range(first, first + B):
            e, r = divmod(g, self.n_chunks)
            perm, shifts = self._epoch(e)
            c = int(perm[r])
            f = int(np.searchsorted(self.offsets, c, side="right") - 1)
            s = int(shifts[f]) + (c - int(self.offsets[f])) * self.T
            chunk = torch.from_numpy(self.data[f][s:s + self.T + 1].astype(np.int64))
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

    files = train_files()
    loader = EpochLoader(files, BLOCK_SIZE)
    train_tokens = loader.n_chunks * BLOCK_SIZE
    file_names = [(os.path.basename(p), r) for p, r in files]

    ck = None
    if resume and os.environ.get("FRESH") != "1" and os.path.exists(CKPT_PATH):
        ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    max_steps = MAX_STEPS or max(1, int(math.ceil(EPOCHS * train_tokens / tok_per_step)))
    if ck is not None:
        cfg = ck["config"]
        if MAX_STEPS is None:
            max_steps = ck.get("max_steps", max_steps)
        if ck.get("files") and [tuple(x) for x in ck["files"]] != file_names and master:
            print("Chú ý: danh sách file dữ liệu khác lúc bắt đầu train. Thứ tự đọc dữ liệu sẽ bị xáo lại "
                  "(vẫn chạy được, nhưng có thể học lặp một phần dữ liệu).")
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
              f"dữ liệu: {len(files)} file, {loader.unique_tokens / 1e6:,.0f}M token khác nhau, "
              f"{train_tokens / 1e6:,.0f}M token mỗi epoch (Wikipedia lặp {WIKI_REPEAT} lần)")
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

    vsets = val_sets()
    assert vsets, "Không có tập val nào (cần val.bin cũ hoặc val_*.bin mới)"
    val_starts = {}
    for name, arr in vsets.items():
        n_val = max(1, (len(arr) - 1) // BLOCK_SIZE)
        if n_val >= MICRO_BATCH * world:
            n_val -= n_val % (MICRO_BATCH * world)
        val_starts[name] = (np.arange(n_val) * BLOCK_SIZE)[rank::world]
    if master:
        print("Tập val: " + ", ".join(f"{k} {len(v) / 1e6:.2f}M token" for k, v in vsets.items()))

    @torch.no_grad()
    def evaluate():
        runner.eval()
        res = {}
        for name, arr in vsets.items():
            my_val = val_starts[name]
            tot = torch.zeros(2, device=device)
            for i in range(0, len(my_val), MICRO_BATCH):
                ss = my_val[i:i + MICRO_BATCH]
                batch = np.stack([arr[s:s + BLOCK_SIZE + 1].astype(np.int64) for s in ss])
                t = torch.from_numpy(batch).to(device)
                with ctx:
                    _, loss = runner(t[:, :-1], t[:, 1:])
                tot[0] += loss.float() * len(ss)
                tot[1] += len(ss)
            if ddp:
                dist.all_reduce(tot)
            res[name] = (tot[0] / tot[1]).item()
        runner.train()
        return sum(res.values()) / len(res), res

    def fmt_val(res):
        return " | ".join(f"val {k} {v:.3f}" for k, v in res.items())

    def save(tag=""):
        if not master:
            return
        state = {"model": raw.state_dict(), "opts": [o.state_dict() for o in opts],
                 "scaler": scaler.state_dict(), "step": step,
                 "seen": seen - MICRO_BATCH * world,
                 "best_val": best_val,
                 "train_ema": train_ema, "max_steps": max_steps, "config": raw.cfg, "version": 3,
                 "files": file_names}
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
        if 0 < t0 - s < 24 * 3600:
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
            vl, res = evaluate()
            if master:
                tr = f"{train_ema:.3f}" if train_ema is not None else "?"
                print(f"[eval] bước {step}: train (~100 bước gần nhất) {tr} | {fmt_val(res)} | trung bình {vl:.3f}")
                sample()
            if vl < best_val:
                best_val = vl
                if master:
                    torch.save({"model": raw.state_dict(), "config": raw.cfg, "step": step, "val": vl,
                                "val_sets": res}, BEST_PATH)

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
        vl, res = evaluate()
        if master:
            print(f"[eval cuối] bước {step}: {fmt_val(res)} | trung bình {vl:.3f}")
        if vl < best_val:
            best_val = vl
            if master:
                torch.save({"model": raw.state_dict(), "config": raw.cfg, "step": step, "val": vl,
                            "val_sets": res}, BEST_PATH)
        save("(hoàn tất)")
        if master:
            print(f"Val tốt nhất (trung bình): {best_val:.3f} -> {BEST_PATH}")
            sample()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="(giữ cho tương thích; luôn tự chạy tiếp)")
    ap.parse_known_args()
    train(resume=True)
