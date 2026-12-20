import argparse
import glob
import json
import math
import os
import random
import re
import time
from collections import Counter
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from sam_model import GPT, clean_state_dict, load_gpt, model_config, stream_tokens


def _env(name, default, cast=str):
    v = os.environ.get(name)
    return cast(v) if v not in (None, "") else default


TINY_TEST = os.environ.get("TINY_TEST") == "1"
OUT_DIR = _env("OUT_DIR", "/kaggle/working" if os.path.isdir("/kaggle/working") else "./out_sft_v4")
BASE_MODEL = _env("BASE_MODEL", os.path.join(OUT_DIR, "best_model.pt"))
TOKENIZER = _env("TOKENIZER", os.path.join(OUT_DIR, "tokenizer.json"))
QA_PATH = _env("QA_PATH", os.path.join(OUT_DIR, "qa"))
EXTRA_QA = _env("EXTRA_QA", "")
SFT_PATH = _env("SFT_PATH", os.path.join(OUT_DIR, "sft_model.pt"))
CKPT_PATH = _env("SFT_CKPT", os.path.join(OUT_DIR, "sft_ckpt.pt"))

GROK = _env("GROK", 0, int) == 1
HOLDOUT_FRAC = _env("HOLDOUT_FRAC", 0.05, float)
GROK_EVAL_N = _env("GROK_EVAL_N", 80, int)
METRICS_PATH = _env("METRICS_PATH", os.path.join(OUT_DIR, "grok_metrics.jsonl" if GROK else "sft_metrics.jsonl"))

EPOCHS = _env("EPOCHS", 30, int)
MULTI_FRAC = _env("MULTI_FRAC", 0.30, float)
TURNS_FRAC = _env("TURNS_FRAC", 0.0, float)
LOWER_FRAC = _env("LOWER_FRAC", 0.0, float)
MAX_LEN = _env("MAX_LEN", 1024, int)
MAX_BATCH_TOK = _env("MAX_BATCH_TOK", 8192, int)
MAX_BATCH_EX = _env("MAX_BATCH_EX", 64, int)
LR = _env("LR", 5e-5, float)
LR_SCHED = _env("LR_SCHED", "const" if GROK else "cosine")
MIN_LR = LR / 10
WARMUP = 100
WEIGHT_DECAY = _env("WEIGHT_DECAY", 0.1, float)
GRAD_CLIP = 1.0
MAX_HOURS = _env("MAX_HOURS", 11.3, float)
EVAL_COMBOS = _env("EVAL_COMBOS", 120, int)
EM_SAMPLE = 150
EPOCH_EM = _env("EPOCH_EM", 100, int)
CHAT_HISTORY = _env("CHAT_HISTORY", 0, int)

REPLAY_BIN = _env("REPLAY_BIN", "")
REPLAY_W = _env("REPLAY_W", 0.0 if GROK else 1.0, float)
REPLAY_BS = _env("REPLAY_BS", 4, int)
REPLAY_SEQ = _env("REPLAY_SEQ", 512, int)
VAL_BIN = _env("VAL_BIN", "")
VAL_CHUNKS = _env("VAL_CHUNKS", 64, int)
VAL_TOL = _env("VAL_TOL", 0.30, float)
SAVE_EVERY = _env("SAVE_EVERY", 0 if GROK else 5, int)
if _env("SAVE_EPOCHS", 0, int) == 1:
    SAVE_EVERY = 1
LAST_PATH = _env("SFT_LAST", os.path.join(os.path.dirname(SFT_PATH) or ".", "sft_last.pt"))
PARA_HOLDOUT = _env("PARA_HOLDOUT", 0 if GROK else 1, int) == 1
PROBES = [
    ("Thủ đô của Pháp là gì?", "paris|pa-ri"), ("Thủ đô của Nhật Bản là gì?", "tokyo|tô-ky-ô|tôkyô"),
    ("Thủ đô của Anh là gì?", "luân đôn|london"), ("Thủ đô của Đức là gì?", "berlin|béc-lin|bec lin"),
    ("Thủ đô của Thái Lan là gì?", "bangkok|băng cốc"), ("Thủ đô của Hàn Quốc là gì?", "seoul|xơ-un|xơ un"),
    ("Thủ đô của Trung Quốc là gì?", "bắc kinh|beijing"), ("Thủ đô của Úc là gì?", "canberra|can-bê-ra"),
    ("Thủ đô của Lào là gì?", "viêng chăn|vientiane"), ("Thủ đô của Indonesia là gì?", "jakarta|gia-các-ta"),
    ("Thủ đô của Ai Cập là gì?", "cairo|cai-rô"), ("Thủ đô của Canada là gì?", "ottawa|ốt-ta-oa"),
    ("Thủ đô của Philippines là gì?", "manila|ma-ni-la"), ("Thủ đô của Malaysia là gì?", "kuala lumpur"),
    ("Ai là tác giả Truyện Kiều?", "nguyễn du"), ("Truyện ngắn Chí Phèo là của nhà văn nào?", "nam cao"),
    ("Bài thơ Bánh trôi nước là của ai?", "hồ xuân hương"),
    ("Đỉnh núi cao nhất thế giới là đỉnh nào?", "everest|chomolungma|chô-mô-lung-ma"),
    ("Công thức hóa học của nước là gì?", "h2o|h₂o"), ("Sông dài nhất thế giới là sông nào?", "nile|nin|amazon"),
]
SEED = 1337

GEN = dict(temperature=0.0, top_k=40, top_p=0.9, rep_penalty=1.1, no_repeat_ngram=4)
USER, ASSISTANT, EOT, PAD = "<|user|>", "<|assistant|>", "<|endoftext|>", "<|pad|>"

if TINY_TEST:
    MAX_BATCH_TOK, MAX_BATCH_EX, EVAL_COMBOS, EM_SAMPLE = 4096, 16, 12, 20
    VAL_CHUNKS = min(VAL_CHUNKS, 4)
    EPOCH_EM = min(EPOCH_EM, 10)
    GROK_EVAL_N = min(GROK_EVAL_N, 10)

IDK_RE = re.compile(r"chưa biết|không biết|chưa học|chưa rõ|chưa được học|không có thông tin|"
                    r"không theo dõi được|không dự đoán", re.IGNORECASE)
PERSONA_RE = re.compile(r"(?<!\w)([Tt]ớ|[Tt]ui|Sam|[Cc]ậu)(?!\w)")
GREET_RE = re.compile(r"^(xin chào|chào|chao|hello|helo|hi|hí|hế lô|alo|hey|yo|sam ơi|sam oi)\b", re.I)
THANKS_RE = re.compile(r"cảm ơn|cám ơn|cam on|thank|thanks|tks|thks", re.I)
BYE_RE = re.compile(r"tạm biệt|bye|bai bai|đi đây|gặp lại|ngủ ngon|nói chuyện tiếp|đi ngủ", re.I)
GREET_ANS_RE = re.compile(r"chào|hello|(?<!\w)hi(?!\w)|tớ đây|nghe đây|có tớ", re.I)
MOOD_RE = re.compile(r"xin lỗi|nhầm|sai|buồn|giận|khó chịu|chán|mệt|nhớ|yêu|ghét|tức|khóc|tớ là|mình là|"
                     r"tên tớ|tên mình|mình tên|tớ tên|tên là|đợi|chờ|lâu", re.I)
QWORD_RE = re.compile(r"\?|(?<!\w)(gì|ai|nào|sao|bao nhiêu|bao giờ|mấy|đâu|không|chưa|à|hả|thế nào|"
                      r"như thế nào|ra sao|là gì)(?!\w)", re.I)

STOP = set("""là gì của và có không được trong cho các những một với này đó nào ai bao nhiêu năm
người nước thì mà để từ theo khi như ở ra vào lên sao thế nào hay hoặc đã đang sẽ bị do vì tại
trên dưới giữa sau trước nhất nhiều mấy đâu cái con chiếc việc điều tên dùng làm gọi""".split())

LEADS = ["Cho tớ hỏi mấy câu: ", "Sam ơi, ", "Sam ơi cho hỏi ", "Hỏi nhanh nè: ", "Cho mình hỏi: ",
         "Trả lời giúp tớ mấy câu này nha:\n", "Giúp mình mấy câu này với: ", "Cậu ơi, ", "Hỏi chút: ",
         "Mấy câu này trả lời sao nhỉ: ", "cho hỏi "]
COUNT_LEADS = ["Mình có {n} câu hỏi: ", "Tớ hỏi {n} câu nha: ", "{N} câu hỏi nè: ", "Cho tớ hỏi {n} câu: ",
               "Có {n} câu cần cậu trả lời:\n"]
NUM_WORD = {2: "hai", 3: "ba", 4: "bốn", 5: "năm"}
CONNECTORS = ["Còn", "À mà", "Với lại", "Thêm nữa,", "Rồi", "Tiện thể cho hỏi", "Cho hỏi thêm:", "Mà",
              "Thế còn", "Ngoài ra,", "và", "với", "rồi", "còn", "à mà", "thêm câu nữa:"]

REWORD = [lambda q: "Sam ơi, " + uncap(q), lambda q: lower_plain(q), lambda q: "Cho mình hỏi: " + q,
          lambda q: "cậu biết " + uncap(strip_q(q)) + " không?", lambda q: strip_q(q) + " vậy?",
          lambda q: "Hỏi nhanh nè, " + uncap(strip_q(q)) + "?"]

_DATE = re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|\b(?:1[0-9]{3}|20\d{2})\b")
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_OP = re.compile(r"\d\s*[-+*/%^×÷·]\s*-?\d|\d\s*(?:mod|div|xor|and|or)\s*\d", re.I)
_CUE = re.compile(r"(?i)\b(tính|bao nhiêu|bằng mấy|là mấy|ra mấy|giá trị|kết quả|đổi|thứ tự|in ra|xuất ra|đầu ra|"
                  r"tổng|tích|thương|DFS|BFS|Dijkstra|MSE|entropy|IG|độ khó|độ phân biệt|khoảng cách|xác suất|"
                  r"ước|cơ số|tràn|mã hex|còn lại|đỉnh heap|độ dài|ngắn nhất|định thức|giá trị riêng)\b")


def read_pairs(path):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(ln) for ln in f if ln.strip()]
    else:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [])
        rows = data
    out = []
    for r in rows:
        if isinstance(r, dict):
            q = str(r.get("message") or r.get("question") or "").strip()
            a = str(r.get("response") or r.get("answer") or "").strip()
            if q and a:
                out.append((q, a))
    return out


def load_pairs(*paths):
    files = []
    for p in paths:
        if not p:
            continue
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "**", "*.json"), recursive=True)
                            + glob.glob(os.path.join(p, "**", "*.jsonl"), recursive=True))
        elif os.path.isfile(p):
            files.append(p)
    assert files, f"Không thấy file hỏi đáp nào ở {paths}"
    pairs, seen = [], set()
    for f in files:
        n = 0
        for q, a in read_pairs(f):
            if q not in seen:
                seen.add(q)
                pairs.append((q, a))
                n += 1
        print(f"  {os.path.basename(f)}: {n} cặp")
    print(f"Tổng: {len(pairs)} cặp hỏi đáp (đã bỏ câu hỏi trùng)")
    return pairs


def is_idk(a):
    return bool(IDK_RE.search(a))


def is_persona(q, a):
    return bool(PERSONA_RE.search(a)) and not is_idk(a)


def kind_of(q, a):
    if is_idk(a):
        return "idk"
    if not PERSONA_RE.search(a):
        return "fact"
    words = len(q.split())
    if THANKS_RE.search(q):
        return "thanks"
    if BYE_RE.search(q) and words <= 8:
        return "bye"
    if (GREET_RE.search(q.strip()) and words <= 5 and GREET_ANS_RE.search(a)
            and not QWORD_RE.search(GREET_RE.sub("", q.strip())) and not MOOD_RE.search(q)):
        return "greet"
    if "?" in q and words <= 15 and not MOOD_RE.search(q):
        return "ask"
    return "chat"


def norm(t):
    t = re.sub(r"[^\w\s/]", " ", t.lower())
    return " ".join(t.split())


def content_words(q):
    return {w for w in norm(q).split() if len(w) > 2 and w not in STOP and not w.isdigit()}


def jaccard(a, b):
    a, b = set(norm(a).split()), set(norm(b).split())
    return len(a & b) / max(1, len(a | b))


def strip_q(q):
    return q.strip().rstrip(" ?？!.。…").strip()


def lower_plain(q):
    return " ".join(re.sub(r"[?？!.,;:\"“”()]", " ", q.lower()).split())


def uncap(s):
    w = s.split(" ", 1)
    if len(w) == 2 and w[0][:1].isupper() and w[0][1:].islower() and w[1][:1].islower():
        return w[0].lower() + " " + w[1]
    return s


class Combiner:
    def __init__(self, pairs, rng):
        self.rng = rng
        self.by = {}
        for q, a in pairs:
            self.by.setdefault(kind_of(q, a), []).append((q, a))
        self.facts = self.by.get("fact", [])
        df = {}
        self.words = [content_words(q) for q, _ in self.facts]
        for ws in self.words:
            for w in ws:
                df[w] = df.get(w, 0) + 1
        self.index = {}
        for i, ws in enumerate(self.words):
            for w in ws:
                if 2 <= df[w] <= 60:
                    self.index.setdefault(w, []).append(i)

    def stats(self):
        return {k: len(v) for k, v in sorted(self.by.items())}

    def _ok(self, chosen, cand):
        q, a = cand
        for q2, a2 in chosen:
            if norm(q) == norm(q2) or norm(a) == norm(a2) or jaccard(q, q2) >= 0.5:
                return False
        return True

    def pick_parts(self, k):
        rng, parts = self.rng, []
        related = rng.random() < 0.35
        seed = rng.randrange(len(self.facts))
        parts.append(self.facts[seed])
        pool = []
        if related:
            ws = [w for w in self.words[seed] if w in self.index]
            if ws:
                pool = [i for i in self.index[rng.choice(ws)] if i != seed]
                rng.shuffle(pool)
        tries = 0
        while len(parts) < k and tries < 40:
            tries += 1
            if pool:
                cand = self.facts[pool.pop()]
            else:
                cand = rng.choice(self.facts)
            if self._ok(parts, cand):
                parts.append(cand)
        r = rng.random()
        special = None
        if r < 0.12 and self.by.get("idk"):
            special = rng.choice(self.by["idk"])
        elif r < 0.20 and self.by.get("ask"):
            special = rng.choice(self.by["ask"])
        if special and self._ok(parts, special):
            parts[rng.randrange(len(parts))] = special
        rng.shuffle(parts)
        return parts

    def join_questions(self, qs):
        rng, n = self.rng, len(qs)
        style = rng.choices(["space", "comma", "semi", "lines", "number", "plain", "connect"],
                            [14, 16, 6, 10, 18, 16, 20])[0]
        numbered = False
        if style == "space":
            msg = " ".join(q if q.rstrip()[-1:] in "?!." else q + "?" for q in qs)
        elif style == "comma":
            s = [strip_q(qs[0])] + [uncap(strip_q(q)) for q in qs[1:]]
            last = rng.choice([" và ", ", ", " với ", ", còn "])
            msg = ", ".join(s[:-1]) + last + s[-1] + rng.choice(["?", "?", "", " vậy?", " nhỉ?"])
        elif style == "semi":
            msg = "; ".join(strip_q(q) for q in qs) + rng.choice(["?", ""])
        elif style == "lines":
            msg = "\n".join(q if rng.random() < 0.7 else strip_q(q) for q in qs)
        elif style == "number":
            numbered = True
            fmt = rng.choice(["{i}. {q}", "{i}) {q}", "Câu {i}: {q}", "{i}/ {q}", "({i}) {q}"])
            sep = rng.choice(["\n", "\n", " "])
            msg = sep.join(fmt.format(i=i + 1, q=q) for i, q in enumerate(qs))
        elif style == "plain":
            joins = [rng.choice([" ", " ", " và ", " với ", " rồi ", " còn "]) for _ in qs[1:]]
            msg = lower_plain(qs[0]) + "".join(j + lower_plain(q) for j, q in zip(joins, qs[1:]))
        else:
            msg = qs[0] if qs[0].rstrip()[-1:] in "?!." else qs[0] + "?"
            for q in qs[1:]:
                c = rng.choice(CONNECTORS)
                body = uncap(strip_q(q))
                if c[0].islower():
                    msg = msg.rstrip(" ?") + " " + c + " " + body + "?"
                else:
                    msg += " " + c + " " + body + "?"
        r = rng.random()
        if r < 0.10:
            lead = rng.choice(COUNT_LEADS)
            msg = lead.format(n=n, N=str(n) if rng.random() < 0.5 else NUM_WORD[n].capitalize()) + msg
        elif r < 0.35 and style != "plain":
            msg = rng.choice(LEADS) + (msg[0].lower() + msg[1:] if msg[:1].isupper() and msg[1:2].islower()
                                       and not msg.startswith(("1", "(")) else msg)
        return msg, numbered

    def combo(self, k=None):
        rng = self.rng
        k = k or rng.choices([2, 3, 4], [35, 40, 25])[0]
        parts = self.pick_parts(k)
        k = len(parts)
        if k < 2:
            return None
        msg, numbered = self.join_questions([q for q, _ in parts])
        answers = [a for _, a in parts]
        lines = []
        if self.by.get("greet") and rng.random() < 0.12:
            gq, ga = rng.choice(self.by["greet"])
            msg = gq.rstrip() + rng.choice([", ", "! ", "\n", " "]) + msg
            lines.append(ga)
        if numbered or k >= 3 or rng.random() < 0.5:
            lines += [f"{i + 1}. {a}" for i, a in enumerate(answers)]
        else:
            lines += answers
        if self.by.get("thanks") and rng.random() < 0.08:
            tq, ta = rng.choice(self.by["thanks"])
            msg = msg.rstrip() + " " + tq.strip()
            lines.append(ta)
        return msg, "\n".join(lines), [a for a in answers]

    def single(self, pairs):
        q, a = self.rng.choice(pairs)
        if self.rng.random() < LOWER_FRAC:
            q = lower_plain(q) or q
        return q, a


def build_epoch(pairs, comb, epoch):
    rng = random.Random(SEED * 100 + epoch)
    comb.rng = rng
    items = []
    for q, a in pairs:
        items.append([(q, a)])
        if rng.random() < LOWER_FRAC:
            lq = lower_plain(q)
            if lq and lq != q:
                items.append([(lq, a)])
    n_single = len(items)
    n_combo = int(n_single * MULTI_FRAC / max(1e-9, 1 - MULTI_FRAC - TURNS_FRAC))
    n_turns = int(n_single * TURNS_FRAC / max(1e-9, 1 - MULTI_FRAC - TURNS_FRAC))
    for _ in range(n_combo):
        c = comb.combo()
        if c:
            items.append([(c[0], c[1])])
    chat_pool = pairs
    for _ in range(n_turns):
        conv = []
        for _ in range(rng.choice([2, 2, 3, 4])):
            if rng.random() < 0.3:
                c = comb.combo(k=rng.choice([2, 2, 3]))
                if c:
                    conv.append((c[0], c[1]))
                    continue
            conv.append(comb.single(chat_pool))
        items.append(conv)
    rng.shuffle(items)
    return items, n_single, n_combo, n_turns


class ChatFormat:
    def __init__(self, tok):
        self.tok = tok
        ids = {t: tok.token_to_id(t) for t in (USER, ASSISTANT, EOT, PAD)}
        missing = [t for t, i in ids.items() if i is None]
        assert not missing, f"Tokenizer thiếu token đặc biệt: {missing}"
        self.user, self.asst, self.eot, self.pad = ids[USER], ids[ASSISTANT], ids[EOT], ids[PAD]

    def enc(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def prompt_ids(self, message, history=()):
        ids = []
        for q, a in history:
            ids += [self.user] + self.enc(q) + [self.asst] + self.enc(a) + [self.eot]
        return ids + [self.user] + self.enc(message) + [self.asst]

    def conversation(self, turns):
        ids, labels = [], []
        for q, a in turns:
            p = [self.user] + self.enc(q) + [self.asst]
            r = self.enc(a) + [self.eot]
            ids += p + r
            labels += [-100] * len(p) + r
        return ids, labels


def make_batches(examples, pad_id, rng, max_tok=MAX_BATCH_TOK, max_ex=MAX_BATCH_EX):
    order = list(range(len(examples)))
    rng.shuffle(order)
    batches = []
    for s in range(0, len(order), 4096):
        chunk = sorted(order[s:s + 4096], key=lambda i: len(examples[i][0]))
        cur, L = [], 0
        for i in chunk:
            n = len(examples[i][0])
            if cur and (max(L, n) * (len(cur) + 1) > max_tok or len(cur) >= max_ex):
                batches.append(cur)
                cur, L = [], 0
            cur.append(i)
            L = max(L, n)
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate(examples, idx, pad_id):
    L = max(len(examples[i][0]) for i in idx)
    x = torch.full((len(idx), L), pad_id, dtype=torch.long)
    y = torch.full((len(idx), L), -100, dtype=torch.long)
    for k, i in enumerate(idx):
        ids, lab = examples[i]
        x[k, : len(ids)] = torch.tensor(ids)
        y[k, : len(ids) - 1] = torch.tensor(lab[1:])
    return x, y


def load_model(path, device):
    if path and os.path.exists(path):
        model = load_gpt(path, device)
        c = model.cfg
        print(f"Đã nạp {path} ({c['n_layer']} lớp, {c['n_embd']} chiều, ngữ cảnh {c['block_size']})")
        return model
    if TINY_TEST:
        print("TINY_TEST: dùng mô hình khởi tạo ngẫu nhiên")
        return GPT(model_config(n_layer=_env("TINY_LAYERS", 2, int), n_head=2,
                                n_embd=_env("TINY_EMBD", 64, int), block_size=1024)).to(device)
    raise FileNotFoundError(f"Không thấy {path}")


def amp_setup(device):
    use_amp = "cuda" in device
    use_bf16 = use_amp and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    ctx = torch.autocast("cuda", dtype=dtype) if use_amp else nullcontext()
    return ctx, use_amp, use_bf16


def sft_loss(model, x, y):
    T = x.size(1)
    h = model.tok_emb(x)
    cos, sin = model.cos[:T], model.sin[:T]
    for i, b in enumerate(model.blocks):
        h = b(h, cos, sin, None, i)
    h = model.norm(h)
    m = y != -100
    logits = model.head(h[m]).float()
    cap = model.cfg.get("logit_softcap")
    if cap:
        logits = cap * torch.tanh(logits / cap)
    return F.cross_entropy(logits, y[m], reduction="sum"), int(m.sum())


@torch.no_grad()
def chat_generate(model, fmt, message, history=(), max_new=200, device="cpu", ctx=nullcontext(), **kw):
    g = dict(GEN, **kw)
    prompt = fmt.prompt_ids(message, history)[-(model.cfg["block_size"] - max_new):]
    stop = {fmt.eot, fmt.user, fmt.asst, fmt.pad}
    out = list(stream_tokens(model, prompt, max_new, g["temperature"], g["top_k"], g["top_p"],
                             g["rep_penalty"], g["no_repeat_ngram"], stop_ids=stop, ctx=ctx))
    return fmt.tok.decode(out).strip()


def covers(output, answer):
    o, a = norm(output), norm(answer)
    if a and a in o:
        return True
    aw = a.split()
    return len(aw) >= 4 and sum(w in set(o.split()) for w in aw) / len(aw) >= 0.8


def open_bin(path, min_tokens):
    if not path or not os.path.exists(path):
        return None
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    return arr if len(arr) > min_tokens else None


def lm_batch(arr, rng, bs, seq, device):
    starts = [rng.randrange(0, len(arr) - seq - 1) for _ in range(bs)]
    buf = torch.from_numpy(np.stack([np.asarray(arr[s:s + seq + 1], dtype=np.int64) for s in starts]))
    return buf[:, :-1].to(device), buf[:, 1:].to(device)


@torch.no_grad()
def text_loss(model, arr, device, ctx, n_chunks=VAL_CHUNKS, seq=1024):
    model.eval()
    seq = min(seq, model.cfg["block_size"], (len(arr) - 1) // max(1, n_chunks))
    step = (len(arr) - seq - 1) // max(1, n_chunks)
    tot, n = 0.0, 0
    for i in range(0, n_chunks, 8):
        starts = [k * step for k in range(i, min(n_chunks, i + 8))]
        buf = torch.from_numpy(np.stack([np.asarray(arr[s:s + seq + 1], dtype=np.int64) for s in starts])).to(device)
        with ctx:
            ls, cnt = sft_loss(model, buf[:, :-1], buf[:, 1:])
        tot += ls.item()
        n += cnt
    return tot / max(1, n)


def probe_hits(model, fmt, probes, device, ctx):
    out = []
    for q, keys in probes:
        a = chat_generate(model, fmt, q, max_new=40, device=device, ctx=ctx)
        out.append((q, a, any(k in a.lower() for k in keys.split("|"))))
    return out


def save_weights(model, path):
    tmp = path + ".tmp"
    torch.save({"model": {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()},
                "config": model.cfg}, tmp)
    os.replace(tmp, path)


def epoch_path(k):
    return os.path.join(os.path.dirname(os.path.abspath(SFT_PATH)), f"sft_epoch{k}.pt")


def _key_words(q):
    w = re.findall(r"\w+", q)
    return ({x.lower() for x in w[1:] if x[0].isupper()} | {x for x in w if any(c.isdigit() for c in x)}
            | set(re.findall(r"['\"“](.+?)['\"”]", q)))


def para_twins(pairs):
    by_a = {}
    for q, a in pairs:
        if kind_of(q, a) == "fact":
            by_a.setdefault(norm(a), []).append((q, a))
    held, drop = [], set()
    for grp in by_a.values():
        if len(grp) < 2:
            continue
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                (qi, ai), (qj, _) = grp[i], grp[j]
                if qi in drop or qj in drop or any(qi == t or qj == t for _, _, t in held):
                    continue
                ki, kj = _key_words(qi), _key_words(qj)
                if ki and ki == kj and jaccard(qi, qj) >= 0.42:
                    held.append((qj, ai, qi))
                    drop.add(qj)
    return [p for p in pairs if p[0] not in drop], held


def reworded(qa, seed=4245):
    rng = random.Random(seed)
    return [(rng.choice(REWORD)(q), a) for q, a in qa]


def cover_rate(model, fmt, qa, device, ctx):
    if not qa:
        return None
    return sum(covers(chat_generate(model, fmt, q, max_new=80, device=device, ctx=ctx), a) for q, a in qa) / len(qa)


def epoch_score(h):
    sim = [v for v in (h.get("reword"), h.get("para")) if v is not None]
    return h["exact"] + (sum(sim) / len(sim) if sim else 0) + h["probe"]


def better(h, best, base_val):
    def key(x):
        ok = base_val is None or x.get("val") is None or x["val"] - base_val <= VAL_TOL
        return (1, epoch_score(x)) if ok else (0, -x["val"])
    return best is None or key(h) > key(best)


def train():
    t_start = time.time()
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx, use_amp, use_bf16 = amp_setup(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not use_bf16)

    for p in (CKPT_PATH, SFT_PATH):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    tok = Tokenizer.from_file(TOKENIZER)
    fmt = ChatFormat(tok)
    pairs = load_pairs(QA_PATH, EXTRA_QA)
    held_rule, held_fact = [], []
    if GROK:
        pairs, held_rule, held_fact = split_holdout(pairs)
        with open(os.path.join(os.path.dirname(os.path.abspath(METRICS_PATH)), "heldout.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"rule": held_rule, "fact": held_fact}, f, ensure_ascii=False, indent=0)
        print(f"Thí nghiệm học thuộc: train {len(pairs)} cặp; giữ lại {len(held_rule) + len(held_fact)} cặp chưa từng "
              f"cho học ({len(held_rule)} câu tính toán/quy tắc, {len(held_fact)} câu kiến thức) | {EPOCHS} epoch, "
              f"LR {LR:g} ({LR_SCHED}), weight decay {WEIGHT_DECAY}")
    comb = Combiner(pairs, random.Random(SEED))
    print("Phân loại cặp:", comb.stats(), "(chỉ fact, idk, ask, greet, thanks được dùng khi ghép)")

    demo = Combiner(pairs, random.Random(7))
    for _ in range(3):
        m, a, _ = demo.combo()
        print("--- Ví dụ câu gộp ---\nNgười dùng: " + m + "\nSam: " + a)

    model = load_model(BASE_MODEL, device)
    print(f"Số tham số: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M | thiết bị: {device} | "
          f"kiểu số: {'bf16' if use_bf16 else ('fp16' if use_amp else 'fp32')}")
    max_len = min(MAX_LEN, model.cfg["block_size"])

    replay = open_bin(REPLAY_BIN, REPLAY_SEQ * 4) if REPLAY_W > 0 else None
    val_arr = open_bin(VAL_BIN, 2048)
    if REPLAY_W > 0:
        print(f"Trộn văn bản pretrain: {REPLAY_BS} đoạn x {REPLAY_SEQ} token mỗi bước, trọng số {REPLAY_W}, từ "
              f"{REPLAY_BIN} ({len(replay) / 1e6:.0f}M token)" if replay is not None else
              f"KHÔNG trộn văn bản pretrain: không thấy file {REPLAY_BIN or '(REPLAY_BIN trống)'}; Sam có thể quên kiến thức chung")
    if val_arr is None:
        print("Không thấy val.bin Wikipedia (VAL_BIN): không đo được mức quên bằng loss, chỉ chấm câu hỏi kiến thức")
    known_q = {norm(q) for q, _ in pairs}
    probes = [(q, k) for q, k in PROBES if norm(q) not in known_q]
    para = []
    if PARA_HOLDOUT:
        pairs_before = len(pairs)
        pairs, para = para_twins(pairs)
        comb = Combiner(pairs, random.Random(SEED))
        print(f"Câu cùng ý viết khác có sẵn trong dữ liệu: {len(para)} nhóm; giữ lại 1 cách hỏi mỗi nhóm để chấm "
              f"(train {len(pairs)}/{pairs_before} cặp, ý đó vẫn được học qua cách hỏi còn lại)")
        for q, a, t in para[:3]:
            print(f"  đã train: {t}\n  chấm:     {q}  ->  {a}")

    def encode_epoch(epoch):
        items, n1, nc, nt = build_epoch(pairs, comb, epoch)
        ex, dropped = [], 0
        for turns in items:
            ids, lab = fmt.conversation(turns)
            if len(ids) > max_len:
                dropped += 1
                continue
            ex.append((ids, lab))
        lens = sorted(len(x) for x, _ in ex)
        pct = lambda p: lens[min(len(lens) - 1, int(p * len(lens)))]
        print(f"[epoch {epoch + 1}] {len(ex)} mẫu: {n1} câu 1 ý, {nc} câu gộp 2-4 ý, {nt} hội thoại nhiều lượt | "
              f"độ dài token: trung vị {pct(0.5)}, 99% {pct(0.99)}, lớn nhất {lens[-1]} | bỏ {dropped} mẫu dài hơn {max_len}")
        return ex

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95), eps=1e-8, fused=use_amp,
    )

    start_epoch, step, split = 0, 0, 1
    hist, base_val, best = [], None, None
    if os.path.exists(CKPT_PATH):
        ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch, step, split = ck["epoch"], ck["step"], ck.get("split", 1)
        hist, base_val, best = ck.get("hist", []), ck.get("base_val"), ck.get("best")
        print(f"Chạy tiếp từ checkpoint: đã xong {start_epoch} epoch, bước {step}")
        del ck

    ex0 = encode_epoch(start_epoch)
    steps_per_epoch = len(make_batches(ex0, fmt.pad, random.Random(0)))
    total = steps_per_epoch * EPOCHS
    print(f"Khoảng {steps_per_epoch} bước mỗi epoch, {total} bước cho {EPOCHS} epoch")

    def lr_at(s):
        if s < WARMUP:
            return LR * (s + 1) / WARMUP
        if LR_SCHED == "const":
            return LR
        p = min(1.0, (s - WARMUP) / max(1, total - WARMUP))
        return MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * p))

    em_rng = random.Random(4243)
    em_pool = [p for p in pairs if kind_of(*p) == "fact"]
    em_pairs = em_rng.sample(em_pool, min(EPOCH_EM, len(em_pool)))
    rw_pairs = reworded(em_pairs)
    if GROK:
        g_rng = random.Random(4244)
        g_sets = {"train": g_rng.sample(em_pool, min(GROK_EVAL_N, len(em_pool))),
                  "rule": g_rng.sample(held_rule, min(GROK_EVAL_N, len(held_rule))),
                  "fact": g_rng.sample(held_fact, min(GROK_EVAL_N, len(held_fact)))}

    def save_ckpt(epoch_done):
        tmp = CKPT_PATH + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch_done, "step": step, "split": split, "config": model.cfg,
                    "hist": hist, "base_val": base_val, "best": best}, tmp)
        os.replace(tmp, CKPT_PATH)

    if start_epoch == 0 and not GROK:
        if val_arr is not None:
            base_val = text_loss(model, val_arr, device, ctx)
        ph = probe_hits(model, fmt, probes, device, ctx)
        print(f"[trước fine-tune] loss Wikipedia chưa học {base_val:.3f}" if base_val is not None else "[trước fine-tune]",
              f"| kiến thức ngoài file {sum(h for *_, h in ph)}/{len(ph)} (mô hình pretrain chưa quen kiểu hỏi đáp nên thường thấp)")
    rrng = random.Random(SEED + 99 + start_epoch)

    model.train()
    t0, stopped = time.time(), False
    for epoch in range(start_epoch, EPOCHS):
        ex = ex0 if epoch == start_epoch else encode_epoch(epoch)
        batches = make_batches(ex, fmt.pad, random.Random(SEED + epoch))
        run_loss, run_n = 0.0, 0
        ep_loss, ep_n = 0.0, 0
        rep_loss, rep_n = 0.0, 0
        for bi, idx in enumerate(batches):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            while True:
                try:
                    parts = [p for p in (idx[i::split] for i in range(split)) if p]
                    n_tok = sum(sum(1 for t in ex[i][1][1:] if t != -100) for i in idx)
                    tot = 0.0
                    for part in parts:
                        x, y = collate(ex, part, fmt.pad)
                        x, y = x.to(device), y.to(device)
                        with ctx:
                            loss_sum, _ = sft_loss(model, x, y)
                        scaler.scale(loss_sum / max(1, n_tok)).backward()
                        tot += loss_sum.item()
                    if replay is not None:
                        xr, yr = lm_batch(replay, rrng, REPLAY_BS, REPLAY_SEQ, device)
                        nr = xr.numel()
                        for k in range(min(split, REPLAY_BS)):
                            sl = slice(k, None, min(split, REPLAY_BS))
                            with ctx:
                                lr_sum, _ = sft_loss(model, xr[sl], yr[sl])
                            scaler.scale(REPLAY_W * lr_sum / nr).backward()
                            rep_loss += lr_sum.item()
                        rep_n += nr
                    break
                except torch.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    split *= 2
                    print(f"Tràn bộ nhớ GPU, chia mỗi batch thành {split} phần rồi chạy lại")
                    if split > 64:
                        raise
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            run_loss += tot
            run_n += n_tok
            ep_loss += tot
            ep_n += n_tok
            if step % 50 == 0 or bi == len(batches) - 1:
                el = time.time() - t0
                rp = f" | loss văn bản {rep_loss / rep_n:.3f}" if rep_n else ""
                print(f"epoch {epoch + 1} | bước {bi + 1}/{len(batches)} (tổng {step}/{total}) | "
                      f"loss {run_loss / max(1, run_n):.3f}{rp} | lr {lr_at(step):.1e} | {el / 60:.1f} phút")
                run_loss, run_n = 0.0, 0
                rep_loss, rep_n = 0.0, 0
            if (time.time() - t_start) / 3600 > MAX_HOURS:
                print(f"Sắp hết {MAX_HOURS} giờ: dừng giữa epoch {epoch + 1}, chạy lại notebook sẽ làm lại epoch này")
                stopped = True
                break
        if stopped:
            break
        for q in ["xin chào", "bạn tên gì"]:
            print(f"  Hỏi: {q}\n  Sam: {chat_generate(model, fmt, q, max_new=60, device=device, ctx=ctx)}")
        if GROK:
            t_ev = time.time()
            row = {"epoch": epoch + 1, "step": step, "train_loss": round(ep_loss / max(1, ep_n), 4),
                   "held_loss_rule": teacher_loss(model, fmt, held_rule, device, ctx),
                   "held_loss_fact": teacher_loss(model, fmt, held_fact, device, ctx)}
            for name, qa in g_sets.items():
                e, f1 = score_set(model, fmt, qa, device, ctx)
                row[f"{name}_exact"], row[f"{name}_f1"] = e, f1
            row["minutes"] = round((time.time() - t0) / 60, 1)
            write_metrics(row)
            fm = lambda v: "-" if v is None else f"{v:.0%}"
            fl = lambda v: "-" if v is None else f"{v:.3f}"
            print(f"[hết epoch {epoch + 1}] loss train {row['train_loss']:.3f} | loss câu chưa học: quy tắc "
                  f"{fl(row['held_loss_rule'])}, kiến thức {fl(row['held_loss_fact'])}\n"
                  f"  đúng y hệt / trùng từ: đã học {fm(row['train_exact'])} / {fm(row['train_f1'])} | "
                  f"chưa học (quy tắc) {fm(row['rule_exact'])} / {fm(row['rule_f1'])} | "
                  f"chưa học (kiến thức) {fm(row['fact_exact'])} / {fm(row['fact_f1'])} "
                  f"| chấm mất {(time.time() - t_ev) / 60:.1f} phút")
            save_ckpt(epoch + 1)
            print(f"[hết epoch {epoch + 1}] đã lưu checkpoint {CKPT_PATH}")
        else:
            t_ev = time.time()
            hit = exact_hits(model, fmt, em_pairs, device, ctx) / max(1, len(em_pairs))
            rw = cover_rate(model, fmt, rw_pairs, device, ctx)
            pr = cover_rate(model, fmt, [(q, a) for q, a, _ in para], device, ctx)
            ph = probe_hits(model, fmt, probes, device, ctx)
            val = text_loss(model, val_arr, device, ctx) if val_arr is not None else None
            h = {"epoch": epoch + 1, "step": step, "train_loss": round(ep_loss / max(1, ep_n), 4), "exact": hit,
                 "reword": rw, "para": pr, "probe": sum(x for *_, x in ph) / max(1, len(ph)), "val": val,
                 "base_val": base_val, "minutes": round((time.time() - t0) / 60, 1)}
            hist.append(h)
            write_metrics(h)
            for q, a, ok in ph[:3]:
                print(f"  Hỏi: {q}\n  Sam: {a}")
            fm = lambda v: "-" if v is None else f"{v:.0%}"
            vs = "" if val is None else f" | loss Wikipedia chưa học {val:.3f}" + (
                f" ({val - base_val:+.3f})" if base_val is not None else "")
            print(f"[hết epoch {epoch + 1}] đúng y hệt {fm(hit)} | câu đã học hỏi kiểu khác {fm(rw)} | "
                  f"câu cùng ý viết khác (chưa học cách hỏi này) {fm(pr)} | kiến thức ngoài file "
                  f"{sum(x for *_, x in ph)}/{len(ph)}{vs} | chấm mất {(time.time() - t_ev) / 60:.1f} phút")
            if better(h, best, base_val):
                best = h
                save_weights(model, SFT_PATH)
                print(f"[hết epoch {epoch + 1}] tốt nhất tới giờ, đã lưu {SFT_PATH}")
            else:
                print(f"[hết epoch {epoch + 1}] chưa tốt hơn epoch {best['epoch']}, giữ {SFT_PATH} của epoch đó")
            if SAVE_EVERY and ((epoch + 1) % SAVE_EVERY == 0 or epoch + 1 == EPOCHS):
                save_weights(model, epoch_path(epoch + 1))
                print(f"[hết epoch {epoch + 1}] lưu thêm {epoch_path(epoch + 1)}")
            save_ckpt(epoch + 1)
        model.train()

    if stopped:
        return
    if hist and not GROK:
        save_weights(model, LAST_PATH)
        print(f"Đã lưu mô hình epoch cuối vào {LAST_PATH}")
    if hist and best is not None:
        print("\nTổng kết (loss Wikipedia càng tăng so với trước fine-tune là càng quên kiến thức chung):")
        if base_val is not None:
            print(f"  trước fine-tune: loss Wikipedia {base_val:.3f}")
        fm = lambda v: "-" if v is None else f"{v:.0%}"
        for h in hist:
            v = "-" if h["val"] is None else f"{h['val']:.3f}" + (f" ({h['val'] - base_val:+.3f})" if base_val is not None else "")
            print(f"  epoch {h['epoch']:>2}: đúng y hệt {fm(h['exact'])} | hỏi kiểu khác {fm(h['reword'])} | "
                  f"cùng ý viết khác {fm(h['para'])} | ngoài file {fm(h['probe'])} | loss Wikipedia {v}"
                  + ("   <- chọn" if h["epoch"] == best["epoch"] else ""))
        ok = base_val is None or best.get("val") is None or best["val"] - base_val <= VAL_TOL
        print(f"Dùng mô hình sau epoch {best['epoch']}: {SFT_PATH} ("
              + (f"điểm cao nhất trong các epoch có loss Wikipedia tăng không quá {VAL_TOL}" if ok else
                 f"không epoch nào giữ được loss Wikipedia trong +{VAL_TOL}, lấy epoch quên ít nhất")
              + f"; {(time.time() - t0) / 60:.1f} phút train)")
        model.load_state_dict(clean_state_dict(torch.load(SFT_PATH, map_location="cpu", weights_only=False)))
    else:
        if GROK:
            torch.save({"model": model.state_dict(), "config": model.cfg}, SFT_PATH)
        else:
            save_weights(model, SFT_PATH)
        print(f"Đã lưu mô hình đã fine-tune vào {SFT_PATH} ({(time.time() - t0) / 60:.1f} phút train)")
    evaluate(model, fmt, pairs, device, ctx)
    if os.path.exists(CKPT_PATH) and os.environ.get("KEEP_CKPT", "1" if GROK else "0") != "1":
        os.remove(CKPT_PATH)


def is_rule_q(q):
    t = _DATE.sub(" ", q)
    n = len(_NUM.findall(t))
    return (n >= 2 and bool(_OP.search(t) or _CUE.search(t))) or n >= 3


def split_holdout(pairs):
    rng = random.Random(2024)
    facts = [i for i, p in enumerate(pairs) if kind_of(*p) == "fact"]
    held_idx = set(rng.sample(facts, int(len(facts) * HOLDOUT_FRAC)))
    train = [p for i, p in enumerate(pairs) if i not in held_idx]
    held = [p for i, p in enumerate(pairs) if i in held_idx]
    return train, [p for p in held if is_rule_q(p[0])], [p for p in held if not is_rule_q(p[0])]


def token_f1(out, ans):
    o, a = norm(out).split(), norm(ans).split()
    if not o or not a:
        return float(o == a)
    common = sum((Counter(o) & Counter(a)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(o), common / len(a)
    return 2 * pr * rc / (pr + rc)


def score_set(model, fmt, qa, device, ctx):
    if not qa:
        return None, None
    ex = f1 = 0.0
    for q, a in qa:
        out = chat_generate(model, fmt, q, max_new=120, device=device, ctx=ctx)
        ex += norm(out) == norm(a)
        f1 += token_f1(out, a)
    return ex / len(qa), f1 / len(qa)


@torch.no_grad()
def teacher_loss(model, fmt, qa, device, ctx):
    if not qa:
        return None
    model.eval()
    ex = [fmt.conversation([p]) for p in qa]
    tot = n = 0
    for i in range(0, len(ex), 32):
        x, y = collate(ex, list(range(i, min(i + 32, len(ex)))), fmt.pad)
        with ctx:
            l, k = sft_loss(model, x.to(device), y.to(device))
        tot += l.item()
        n += k
    return tot / max(1, n)


def write_metrics(row):
    rows = []
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
    rows = [r for r in rows if r["epoch"] < row["epoch"]] + [row]
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def exact_hits(model, fmt, qa, device, ctx):
    return sum(norm(chat_generate(model, fmt, q, max_new=80, device=device, ctx=ctx)) == norm(a) for q, a in qa)


def evaluate(model, fmt, pairs, device, ctx):
    model.eval()
    rng = random.Random(4242)
    comb = Combiner(pairs, rng)
    known = [p for p in pairs if kind_of(*p) == "fact"]
    em_pairs = rng.sample(known, min(EM_SAMPLE, len(known)))
    hit = exact_hits(model, fmt, em_pairs, device, ctx)
    print(f"\nCâu 1 ý đã học ({len(em_pairs)} câu): đúng y hệt {hit / max(1, len(em_pairs)):.0%}")
    by_k, shown = {}, 0
    for i in range(EVAL_COMBOS):
        c = comb.combo(k=2 + i % 3)
        if not c:
            continue
        msg, _, answers = c
        out = chat_generate(model, fmt, msg, max_new=min(400, 70 * len(answers)), device=device, ctx=ctx)
        got = [covers(out, a) for a in answers]
        pos = [norm(out).find(norm(a)) for a in answers]
        in_order = all(p >= 0 for p in pos) and pos == sorted(pos)
        s = by_k.setdefault(len(answers), [0, 0, 0, 0])
        s[0] += 1
        s[1] += all(got)
        s[2] += sum(got) / len(got)
        s[3] += in_order
        if shown < 3:
            shown += 1
            print(f"--- Câu gộp {len(answers)} ý ---\nNgười dùng: {msg}\nSam: {out}\nĐáp án: {answers}")
    print("Câu gộp mới (ghép khác lúc train):")
    for k in sorted(by_k):
        n, full, part, order = by_k[k]
        print(f"  {k} ý ({n} câu): đủ mọi ý {full / n:.0%} | trung bình mỗi câu nêu đúng {part / n:.0%} số ý | "
              f"đủ ý và đúng thứ tự {order / n:.0%}")


def chat():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx, _, _ = amp_setup(device)
    fmt = ChatFormat(Tokenizer.from_file(TOKENIZER))
    model = load_model(SFT_PATH, device)
    model.eval()
    history = []
    print("Gõ câu hỏi, Enter để gửi. 'moi' để xóa lịch sử, 'thoat' để dừng."
          + ("" if CHAT_HISTORY else " (chỉ gửi câu hiện tại, không kèm lịch sử)"))
    while True:
        q = input("Bạn: ").strip()
        if q.lower() in ("thoat", "exit", "quit"):
            break
        if q.lower() == "moi":
            history = []
            continue
        if q:
            a = chat_generate(model, fmt, q, history[-CHAT_HISTORY:] if CHAT_HISTORY else (), device=device, ctx=ctx)
            print("Sam:", a)
            history.append((q, a))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chat", action="store_true")
    args, _ = ap.parse_known_args()
    chat() if args.chat else train()
