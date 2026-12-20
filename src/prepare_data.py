import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
import unicodedata

import fsspec
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from tokenizers import Tokenizer


def _env(name, default, cast=str):
    v = os.environ.get(name)
    return default if v in (None, "") else cast(v)


OUT_DATA = _env("OUT_DATA", "./data_v3")
TOKENIZER = _env("TOKENIZER", os.path.join(OUT_DATA, "tokenizer.json"))
TMP_DIR = _env("TMP_DIR", "/content/tmp_v3" if os.path.isdir("/content") else "./tmp_v3")
SHARD_TOKENS = int(_env("SHARD_M", 200, float) * 1e6)
MAX_HOURS = _env("MAX_HOURS", 11.0, float)
MIN_FREE_GB = _env("MIN_FREE_GB", 2.0, float)
LOCAL_ROOT = _env("LOCAL_ROOT", "")
SEED = 1337

VAL_MOD = _env("VAL_MOD", 500, int)
VAL_TOKENS_PER_SOURCE = 1_000_000
MIN_CHARS = 200

SOURCES = [
    dict(name="fw2hq", repo="epfml/FineWeb2-HQ", lang="vie_Latn", target_m=3500, max_chars=100_000),
    dict(name="pdf", repo="HuggingFaceFW/finepdfs", lang="vie_Latn", target_m=1000, max_chars=60_000),
    dict(name="fw2", repo="HuggingFaceFW/fineweb-2", lang="vie_Latn", target_m=0, max_chars=100_000),
]
TEXT_COLUMNS = ["text"]

VI_CHARS = set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")


def apply_targets():
    spec = _env("TARGET_M", "")
    for part in filter(None, (p.strip() for p in spec.split(","))):
        k, v = part.split("=")
        for s in SOURCES:
            if s["name"] == k.strip():
                s["target_m"] = float(v)


def clean(text, max_chars):
    if not isinstance(text, str):
        return None, "rong"
    text = unicodedata.normalize("NFC", text.replace("\r", ""))
    if max_chars and len(text) > max_chars:
        cut = text.rfind("\n", 0, max_chars)
        text = text[:cut if cut > max_chars // 2 else max_chars]
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]
    text = "\n".join(lines)
    if len(text) <= MIN_CHARS:
        return None, "ngan"
    sample = text[:6000].lower()
    nonspace = sum(not c.isspace() for c in sample)
    letters = sum(c.isalpha() for c in sample)
    if letters < 0.65 * max(1, nonspace):
        return None, "nhieu_so_ky_hieu"
    vi = sum(c in VI_CHARS for c in sample)
    if vi < 0.08 * max(1, letters):
        return None, "khong_phai_tieng_viet"
    if len(lines) >= 6 and len(set(lines)) < 0.7 * len(lines):
        return None, "lap_dong"
    return text, None


def doc_hash(text):
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return int.from_bytes(hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest(), "little")


def get_fs():
    if LOCAL_ROOT:
        return fsspec.filesystem("file")
    return HfFileSystem(token=os.environ.get("HF_TOKEN") or None)


def full_path(repo, path):
    return os.path.join(LOCAL_ROOT, repo, path) if LOCAL_ROOT else f"datasets/{repo}/{path}"


def list_parquet(repo, lang):
    if LOCAL_ROOT:
        base = os.path.join(LOCAL_ROOT, repo)
        out = []
        for root, _, files in os.walk(base):
            for f in files:
                p = os.path.relpath(os.path.join(root, f), base)
                if p.endswith(".parquet"):
                    out.append(p)
    else:
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        out = []
        for sub in (f"data/{lang}/train", f"data/{lang}", lang, f"{lang}/train"):
            try:
                items = api.list_repo_tree(repo, path_in_repo=sub, repo_type="dataset", recursive=True)
                out = [it.path for it in items if it.path.endswith(".parquet")]
            except Exception:
                out = []
            if out:
                break
        if not out:
            out = [p for p in api.list_repo_files(repo, repo_type="dataset") if p.endswith(".parquet")]
    keep = []
    for p in out:
        parts = p.split("/")
        if lang in parts and "test" not in parts and not any(x.endswith("_removed") for x in parts):
            keep.append(p)
    return sorted(keep)


def retry(fn, what, tries=8):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                raise
            wait = min(300, 10 * 2 ** i)
            print(f"  lỗi khi {what}: {type(e).__name__}: {str(e)[:150]} | thử lại sau {wait}s", flush=True)
            time.sleep(wait)


def iter_row_groups(fs, repo, path, start_rg):
    fp = full_path(repo, path)
    state = {"f": None, "pf": None}

    def open_file():
        if state["f"] is not None:
            try:
                state["f"].close()
            except Exception:
                pass
        state["f"] = fs.open(fp, "rb", block_size=32 << 20) if not LOCAL_ROOT else open(fp, "rb")
        state["pf"] = pq.ParquetFile(state["f"])

    retry(open_file, f"mở {path}")
    names = state["pf"].schema_arrow.names
    col = next((c for c in TEXT_COLUMNS if c in names), None)
    assert col, f"{path} không có cột văn bản ({names})"
    n_rg = state["pf"].num_row_groups
    for rg in range(start_rg, n_rg):
        def read():
            try:
                return state["pf"].read_row_group(rg, columns=[col]).column(0).to_pylist()
            except Exception:
                open_file()
                raise
        yield rg, n_rg, retry(read, f"đọc {path} nhóm {rg}")
    state["f"].close()


def state_path():
    return os.path.join(OUT_DATA, "state.json")


def load_state():
    if os.path.exists(state_path()):
        with open(state_path()) as f:
            return json.load(f)
    return {"version": 3, "sources": {}, "train": [], "val": [], "dropped": {}, "kept_docs": 0}


def save_json(obj, path):
    tmp = os.path.join(TMP_DIR, os.path.basename(path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    shutil.copy(tmp, path + ".tmp")
    os.replace(path + ".tmp", path)


def write_manifest(st):
    man = {"version": 3, "tokenizer": os.path.basename(TOKENIZER), "dtype": "uint16",
           "train": st["train"], "val": st["val"],
           "train_tokens": sum(x["tokens"] for x in st["train"]),
           "val_tokens": sum(x["tokens"] for x in st["val"])}
    save_json(man, os.path.join(OUT_DATA, "manifest.json"))


def free_gb(path):
    try:
        return shutil.disk_usage(path).free / 1e9
    except Exception:
        return float("inf")


def main():
    apply_targets()
    os.makedirs(OUT_DATA, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)
    tok = Tokenizer.from_file(TOKENIZER)
    eot = tok.token_to_id("<|endoftext|>")
    assert eot is not None, "tokenizer thiếu <|endoftext|>"
    assert tok.get_vocab_size() < 65536, "vocab quá lớn cho uint16"
    shutil.copy(TOKENIZER, os.path.join(TMP_DIR, "tokenizer.json"))
    if os.path.abspath(TOKENIZER) != os.path.abspath(os.path.join(OUT_DATA, "tokenizer.json")):
        shutil.copy(TOKENIZER, os.path.join(OUT_DATA, "tokenizer.json"))

    st = load_state()
    seen_path = os.path.join(OUT_DATA, "seen_hashes.npy")
    seen = set(np.load(seen_path).tolist()) if os.path.exists(seen_path) else set()
    fs = get_fs()
    t0 = time.time()

    plan = ", ".join(f"{s['name']} {s['target_m']:,.0f}M" for s in SOURCES if s["target_m"] > 0)
    print(f"Mục tiêu (triệu token): {plan} | mỗi mảnh {SHARD_TOKENS / 1e6:,.0f}M | lưu vào {OUT_DATA}")
    print(f"Drive còn trống ~{free_gb(OUT_DATA):,.1f} GB. Cần khoảng "
          f"{sum(s['target_m'] for s in SOURCES) * 2 / 1000:,.1f} GB cho dữ liệu mới.")

    for src in SOURCES:
        name, target = src["name"], int(src["target_m"] * 1e6)
        if target <= 0:
            continue
        ss = st["sources"].setdefault(name, {"file_idx": 0, "rg": 0, "tokens": 0, "val_tokens": 0,
                                             "docs": 0, "done": False, "files": None})
        if ss["done"] or ss["tokens"] >= target:
            print(f"[{name}] đã xong: {ss['tokens'] / 1e6:,.0f}M token")
            continue
        if not ss["files"]:
            files = retry(lambda: list_parquet(src["repo"], src["lang"]), f"liệt kê file {src['repo']}")
            assert files, f"Không tìm thấy file parquet {src['lang']} trong {src['repo']}"
            random.Random(SEED).shuffle(files)
            ss["files"] = files
            save_json(st, state_path())
        files = ss["files"]
        print(f"[{name}] {src['repo']} ({len(files)} file parquet), đang ở file {ss['file_idx']} "
              f"nhóm {ss['rg']}, đã có {ss['tokens'] / 1e6:,.0f}M token", flush=True)

        buf, vbuf = [], []
        buf_n, vbuf_n = 0, 0
        pending = dict(tokens=ss["tokens"], val_tokens=ss["val_tokens"], docs=ss["docs"])
        drop = dict(st["dropped"])
        new_hashes = []
        kept_new = 0
        pos = (ss["file_idx"], ss["rg"])
        t_src, tok_src0 = time.time(), ss["tokens"]

        def flush(final=False):
            nonlocal buf, vbuf, buf_n, vbuf_n, new_hashes, kept_new
            if buf_n == 0 and vbuf_n == 0 and not final:
                return
            need = (buf_n + vbuf_n) * 2 / 1e9
            if free_gb(OUT_DATA) < need + MIN_FREE_GB:
                print(f"Drive gần đầy (còn {free_gb(OUT_DATA):.1f} GB), dừng. Dữ liệu đã lưu vẫn dùng được.")
                sys.exit(0)
            k = len([x for x in st["train"] if x["source"] == name])
            if buf_n:
                fn = f"train_{name}_{k:04d}.bin"
                arr = np.concatenate(buf).astype(np.uint16)
                arr.tofile(os.path.join(TMP_DIR, fn))
                shutil.copy(os.path.join(TMP_DIR, fn), os.path.join(OUT_DATA, fn))
                os.remove(os.path.join(TMP_DIR, fn))
                st["train"].append({"file": fn, "tokens": int(len(arr)), "source": name})
            if vbuf_n:
                fn = f"val_{name}_{k:04d}.bin"
                arr = np.concatenate(vbuf).astype(np.uint16)
                arr.tofile(os.path.join(OUT_DATA, fn))
                st["val"].append({"file": fn, "tokens": int(len(arr)), "source": name})
            if new_hashes:
                seen_arr = np.fromiter(seen, dtype=np.uint64, count=len(seen))
                np.save(os.path.join(TMP_DIR, "seen_hashes.npy"), seen_arr)
                shutil.copy(os.path.join(TMP_DIR, "seen_hashes.npy"), seen_path)
            ss.update(file_idx=pos[0], rg=pos[1], **pending)
            st["dropped"] = drop
            st["kept_docs"] += kept_new
            if final:
                ss["done"] = True
            save_json(st, state_path())
            write_manifest(st)
            buf, vbuf, buf_n, vbuf_n, new_hashes, kept_new = [], [], 0, 0, [], 0
            print(f"  -> đã lưu: {name} {ss['tokens'] / 1e6:,.0f}M token (val {ss['val_tokens'] / 1e6:.2f}M), "
                  f"tổng dữ liệu mới {sum(x['tokens'] for x in st['train']) / 1e6:,.0f}M token", flush=True)

        reached = False
        last_log = [0.0]
        for fi in range(ss["file_idx"], len(files)):
            start_rg = ss["rg"] if fi == ss["file_idx"] else 0
            for rg, n_rg, texts in iter_row_groups(fs, src["repo"], files[fi], start_rg):
                docs, is_val = [], []
                for t in texts:
                    c, why = clean(t, src["max_chars"])
                    if c is None:
                        drop[why] = drop.get(why, 0) + 1
                        continue
                    h = doc_hash(c)
                    if h in seen:
                        drop["trung"] = drop.get("trung", 0) + 1
                        continue
                    seen.add(h)
                    new_hashes.append(h)
                    docs.append(c)
                    is_val.append(h % VAL_MOD == 0 and pending["val_tokens"] < VAL_TOKENS_PER_SOURCE)
                for i in range(0, len(docs), 1000):
                    encs = tok.encode_batch(docs[i:i + 1000])
                    for e, v in zip(encs, is_val[i:i + 1000]):
                        a = np.empty(len(e.ids) + 1, dtype=np.uint16)
                        a[:-1] = e.ids
                        a[-1] = eot
                        if v:
                            vbuf.append(a); vbuf_n += len(a); pending["val_tokens"] += len(a)
                        else:
                            buf.append(a); buf_n += len(a); pending["tokens"] += len(a)
                pending["docs"] += len(docs)
                kept_new += len(docs)
                pos = (fi, rg + 1) if rg + 1 < n_rg else (fi + 1, 0)
                el = time.time() - t_src
                rate = (pending["tokens"] - tok_src0) / max(el, 1e-9)
                if time.time() - last_log[0] > 60 or rg + 1 == n_rg:
                    last_log[0] = time.time()
                    print(f"  [{name}] file {fi + 1}/{len(files)} nhóm {rg + 1}/{n_rg} | "
                          f"{pending['tokens'] / 1e6:,.0f}/{target / 1e6:,.0f}M token | {rate / 1e3:,.0f}k token/s | "
                          f"giữ {len(docs)}/{len(texts)} bài", flush=True)
                if pending["tokens"] >= target:
                    reached = True
                    break
                if buf_n >= SHARD_TOKENS:
                    flush()
                if (time.time() - t0) / 3600 > MAX_HOURS:
                    flush()
                    print(f"Hết {MAX_HOURS} giờ, dừng. Chạy lại ô này để làm tiếp.")
                    return
            if reached:
                break
        flush(final=True)

    man = os.path.join(OUT_DATA, "manifest.json")
    if os.path.exists(man):
        m = json.load(open(man))
        print(f"\nXong. Dữ liệu mới: {m['train_tokens'] / 1e6:,.0f}M token train, "
              f"{m['val_tokens'] / 1e6:.2f}M token val, {st['kept_docs']:,} bài.")
        print("Số bài bị bỏ:", st["dropped"])


if __name__ == "__main__":
    main()
