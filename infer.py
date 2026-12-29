import argparse
import json
import os
import re
from fractions import Fraction
from threading import Thread
from typing import List, Optional

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from config import BaseConfig, SYSTEM_PROMPT


def load_model(adapter_dir: str, base_model_id: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tok_src = adapter_dir if os.path.exists(os.path.join(adapter_dir, "tokenizer_config.json")) else base_model_id
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=dtype, device_map="auto" if device == "cuda" else None, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tokenizer, device


def normalize_num(raw: str) -> Optional[str]:
    s = raw.strip().replace(" ", "")
    m = re.search(r"-?\d[\d.,]*(?:/\d+)?", s)
    if not m:
        return None
    val = m.group(0)
    if "," in val and "." not in val:
        val = val.replace(",", "") if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", val) else val.replace(",", ".")
    elif "," in val and "." in val:
        val = val.replace(",", "")
    return val


def extract_answer(text: str) -> Optional[str]:
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        return normalize_num(boxed[-1])
    m = re.findall(r"(?:Đáp số|Đáp án|Kết quả)[:\s]+([^\n]+)", text, re.IGNORECASE)
    if m:
        return normalize_num(m[-1])
    nums = re.findall(r"-?\d[\d.,]*(?:/\d+)?", text)
    return normalize_num(nums[-1]) if nums else None


def answers_match(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    g = normalize_num(gold)
    if g is None:
        return pred == gold.strip()
    if pred == g:
        return True
    try:
        return abs(float(Fraction(pred)) - float(Fraction(g))) < 1e-4
    except Exception:
        return False


@torch.inference_mode()
def solve_one(model, tokenizer, question: str, max_new_tokens: int = 900, stream: bool = True) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    if stream:
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            streamer=streamer,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        t = Thread(target=model.generate, kwargs=kwargs)
        t.start()
        chunks: List[str] = []
        for piece in streamer:
            print(piece, end="", flush=True)
            chunks.append(piece)
        t.join()
        print()
        return "".join(chunks).strip()

    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


@torch.inference_mode()
def run_eval(adapter_dir: str, base_model_id: str, eval_path: str, limit: int = 200, batch_size: int = 8):
    model, tokenizer, _ = load_model(adapter_dir, base_model_id)
    tokenizer.padding_side = "left"

    with open(eval_path, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f][:limit]

    stats, correct = {}, 0
    for start in tqdm(range(0, len(items), batch_size), desc="Batched Eval"):
        chunk = items[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for it in chunk
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        out_ids = model.generate(
            **inputs,
            max_new_tokens=600,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        replies = tokenizer.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)

        for it, reply in zip(chunk, replies):
            src = it.get("source", "all")
            stats.setdefault(src, [0, 0])
            ok = answers_match(extract_answer(reply), it["answer"])
            stats[src][0] += int(ok)
            stats[src][1] += 1
            correct += int(ok)

    print("\n" + "=" * 50)
    print(f"ĐỘ CHÍNH XÁC: {correct}/{len(items)} ({100.0 * correct / max(1, len(items)):.2f}%)")
    for src, (c, tot) in stats.items():
        print(f"  - {src}: {c}/{tot} ({100.0 * c / max(1, tot):.2f}%)")
    print("=" * 50)


def merge_and_save(adapter_dir: str, base_model_id: str, merge_out: str):
    model, tokenizer, _ = load_model(adapter_dir, base_model_id)
    merged = model.merge_and_unload()
    os.makedirs(merge_out, exist_ok=True)
    merged.save_pretrained(merge_out, safe_serialization=True)
    tokenizer.save_pretrained(merge_out)
    print(f"[Merge] Đã gộp LoRA vào model gốc và lưu tại '{merge_out}'!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=str, default=f"{BaseConfig.out_dir}/best")
    parser.add_argument("--base_model", type=str, default=BaseConfig.base_model_id)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--eval_file", type=str, default=BaseConfig.eval_jsonl)
    parser.add_argument("--eval_limit", type=int, default=200)
    parser.add_argument("--eval_batch", type=int, default=8)
    parser.add_argument("--question", type=str, default="")
    parser.add_argument("--merge_out", type=str, default="", help="Gộp LoRA thành model hoàn chỉnh để nén GGUF")
    args = parser.parse_args()

    if args.merge_out:
        merge_and_save(args.adapter, args.base_model, args.merge_out)
    elif args.eval:
        run_eval(args.adapter, args.base_model, args.eval_file, limit=args.eval_limit, batch_size=args.eval_batch)
    elif args.question:
        m, tok, _ = load_model(args.adapter, args.base_model)
        solve_one(m, tok, args.question, stream=True)
    else:
        m, tok, _ = load_model(args.adapter, args.base_model)
        print("Qwen2.5-Math-1.5B Tiếng Việt đã sẵn sàng! (gõ 'exit' để thoát)")
        while True:
            q = input("\nĐề bài: ").strip()
            if not q or q.lower() in ("exit", "quit", "thoát"):
                break
            solve_one(m, tok, q, stream=True)
