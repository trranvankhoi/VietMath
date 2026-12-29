import argparse
import json
import math
import os
import random
import re
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from config import BaseConfig, SYSTEM_PROMPT


os.environ["TOKENIZERS_PARALLELISM"] = "true"


def fmt_num(x) -> str:
    if isinstance(x, Fraction):
        return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    if isinstance(x, float):
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return str(x)


def gen_synthetic_math(rng: random.Random) -> Tuple[str, str, str]:
    kind = rng.randint(1, 5)

    if kind == 1:
        a, b = rng.randint(10, 500), rng.randint(2, 40)
        c, d = rng.randint(2, 30), rng.randint(10, 200)
        ans = (a + b) * c - d
        q = f"Tính giá trị biểu thức: ({a} + {b}) × {c} - {d}"
        sol = (
            f"Ta thực hiện phép tính trong ngoặc trước, sau đó nhân rồi trừ:\n"
            f"- {a} + {b} = {a + b}\n"
            f"- {a + b} × {c} = {(a + b) * c}\n"
            f"- {(a + b) * c} - {d} = {ans}\n"
            f"Vậy kết quả là \\boxed{{{ans}}}."
        )
        return q, sol, str(ans)

    if kind == 2:
        x = rng.randint(-20, 30)
        a = rng.choice([i for i in range(-12, 13) if i not in (0, 1, -1)])
        c = rng.choice([i for i in range(-10, 11) if i != 0 and i != a])
        b = rng.randint(-30, 30)
        d = (a - c) * x + b
        sb = f"+ {b}" if b >= 0 else f"- {abs(b)}"
        sd = f"+ {d}" if d >= 0 else f"- {abs(d)}"
        q = f"Giải phương trình bậc nhất tìm x: {a}x {sb} = {c}x {sd}"
        sol = (
            f"Chuyển các hạng tử chứa x sang vế trái, hằng số sang vế phải:\n"
            f"({a} - ({c}))x = {d} - ({b})\n"
            f"⇒ {a - c}x = {d - b}\n"
            f"⇒ x = {d - b} / ({a - c}) = {x}\n"
            f"Vậy nghiệm của phương trình là \\boxed{{{x}}}."
        )
        return q, sol, str(x)

    if kind == 3:
        d1, d2 = rng.randint(2, 12), rng.randint(2, 12)
        n1, n2 = rng.randint(1, 15), rng.randint(1, 15)
        res = Fraction(n1, d1) + Fraction(n2, d2)
        lcm = math.lcm(d1, d2)
        m1, m2 = lcm // d1, lcm // d2
        q = f"Tính tổng hai phân số và rút gọn: {n1}/{d1} + {n2}/{d2}"
        sol = (
            f"Quy đồng về mẫu số chung {lcm}:\n"
            f"{n1}/{d1} + {n2}/{d2} = {n1*m1}/{lcm} + {n2*m2}/{lcm} = {n1*m1 + n2*m2}/{lcm}\n"
            f"Rút gọn ta được: \\boxed{{{fmt_num(res)}}}."
        )
        return q, sol, fmt_num(res)

    if kind == 4:
        ga, cho = rng.randint(5, 40), rng.randint(5, 40)
        con, chan = ga + cho, 2 * ga + 4 * cho
        q = f"Vừa gà vừa chó có tất cả {con} con, đếm được {chan} cái chân. Hỏi có bao nhiêu con chó?"
        sol = (
            f"Giả sử tất cả {con} con đều là gà thì số chân là: {con} × 2 = {2*con} (chân).\n"
            f"Số chân bị hụt so với thực tế: {chan} - {2*con} = {chan - 2*con} (chân).\n"
            f"Mỗi con chó hơn mỗi con gà 2 chân nên số con chó là: {chan - 2*con} : 2 = {cho} (con).\n"
            f"Đáp số: \\boxed{{{cho}}}."
        )
        return q, sol, str(cho)

    triples = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25)]
    a0, b0, c0 = rng.choice(triples)
    k = rng.randint(1, 6)
    a, b, c = a0 * k, b0 * k, c0 * k
    q = f"Cho tam giác vuông có độ dài hai cạnh góc vuông lần lượt là {a} cm và {b} cm. Tính độ dài cạnh huyền."
    sol = (
        f"Áp dụng định lý Pythagore:\n"
        f"c² = {a}² + {b}² = {a*a} + {b*b} = {c*c}\n"
        f"⇒ c = √{c*c} = {c} (cm)\n"
        f"Vậy độ dài cạnh huyền là \\boxed{{{c}}}."
    )
    return q, sol, str(c)


VERTEX_SETS = [
    ("A", "B", "C", "D", "E", "H", "K", "I", "O"),
    ("M", "N", "P", "E", "F", "H", "K", "I", "O"),
    ("P", "Q", "R", "S", "T", "H", "K", "J", "O"),
    ("X", "Y", "Z", "D", "E", "H", "K", "M", "O"),
]


def gen_geometry_proof(rng: random.Random) -> Tuple[str, str]:
    A, B, C, D, E, H, K, I, O = rng.choice(VERTEX_SETS)
    kind = rng.randint(1, 4)

    if kind == 1:
        if rng.random() < 0.5:
            q = (
                f"Cho tam giác nhọn {A}{B}{C}, hai đường cao {B}{D} và {C}{E} cắt nhau tại {H} "
                f"({D} ∈ {A}{C}, {E} ∈ {A}{B}). Chứng minh tứ giác {A}{E}{H}{D} nội tiếp."
            )
            sol = (
                f"Hướng phân tích: Chứng minh tổng hai góc đối của tứ giác {A}{E}{H}{D} bằng 180°.\n\n"
                f"Lời giải chi tiết:\n"
                f"1. Vì {B}{D} ⊥ {A}{C} tại {D} nên ∠{A}{D}{H} = 90°.\n"
                f"2. Vì {C}{E} ⊥ {A}{B} tại {E} nên ∠{A}{E}{H} = 90°.\n"
                f"3. Tứ giác {A}{E}{H}{D} có ∠{A}{E}{H} + ∠{A}{D}{H} = 90° + 90° = 180°.\n"
                f"Mà hai góc này ở vị trí đối nhau nên tứ giác {A}{E}{H}{D} nội tiếp đường tròn đường kính {A}{H} (đpcm)."
            )
        else:
            q = (
                f"Cho tam giác nhọn {A}{B}{C}, kẻ các đường cao {B}{D} ({D} ∈ {A}{C}) và {C}{E} ({E} ∈ {A}{B}). "
                f"Chứng minh bốn điểm {B}, {C}, {D}, {E} cùng thuộc một đường tròn."
            )
            sol = (
                f"Hướng phân tích: Chứng minh hai đỉnh kề {D}, {E} cùng nhìn đoạn {B}{C} dưới góc 90°.\n\n"
                f"Lời giải chi tiết:\n"
                f"1. Vì {B}{D} ⊥ {A}{C} tại {D} nên ∠{B}{D}{C} = 90° ⇒ {D} thuộc đường tròn đường kính {B}{C}.\n"
                f"2. Vì {C}{E} ⊥ {A}{B} tại {E} nên ∠{B}{E}{C} = 90° ⇒ {E} thuộc đường tròn đường kính {B}{C}.\n"
                f"Vậy bốn điểm {B}, {C}, {D}, {E} cùng thuộc đường tròn đường kính {B}{C} (đpcm)."
            )
        return q, sol

    if kind == 2:
        M = rng.choice(["S", "P", "M", "N", "T"])
        while M in (A, B, C, O):
            M = rng.choice(["S", "P", "M", "N", "T", "F"])
        q = (
            f"Từ điểm {M} nằm ngoài đường tròn ({O}), kẻ tiếp tuyến {M}{A} ({A} là tiếp điểm) "
            f"và cát tuyến {M}{B}{C} cắt ({O}) tại {B} và {C} ({B} nằm giữa {M} và {C}). "
            f"Chứng minh {M}{A}² = {M}{B} · {M}{C}."
        )
        sol = (
            f"Hướng phân tích: Kẻ thêm đường phụ để tạo hai tam giác đồng dạng chứa {M}{A}, {M}{B}, {M}{C}.\n\n"
            f"Lời giải chi tiết:\n"
            f"1. Kẻ đường phụ: Nối {A}{B} và {A}{C}.\n"
            f"2. Xét Δ{M}{A}{B} và Δ{M}{C}{A} có:\n"
            f"   - ∠{A}{M}{C} chung.\n"
            f"   - ∠{M}{A}{B} = ∠{M}{C}{A} (góc tạo bởi tia tiếp tuyến và dây cung bằng góc nội tiếp cùng chắn cung {A}{B}).\n"
            f"3. ⇒ Δ{M}{A}{B} ∼ Δ{M}{C}{A} (g.g) ⇒ {M}{A}/{M}{C} = {M}{B}/{M}{A} ⇒ {M}{A}² = {M}{B} · {M}{C} (đpcm)."
        )
        return q, sol

    if kind == 3:
        q = (
            f"Cho tam giác nhọn {A}{B}{C} nội tiếp đường tròn ({O}), các đường cao {B}{D}, {C}{E} cắt nhau tại trực tâm {H}. "
            f"Gọi {I} là trung điểm của {B}{C}. Kẻ đường kính {A}{K} của ({O}). "
            f"Chứng minh ba điểm {H}, {I}, {K} thẳng hàng."
        )
        sol = (
            f"Hướng phân tích: Nối {B}{K}, {C}{K} để chứng minh {B}{H}{C}{K} là hình bình hành.\n\n"
            f"Lời giải chi tiết:\n"
            f"1. Kẻ đường phụ: Nối {B}{K} và {C}{K}.\n"
            f"2. Vì {A}{K} là đường kính của ({O}) nên ∠{A}{B}{K} = ∠{A}{C}{K} = 90°.\n"
            f"   - {B}{K} ⊥ {A}{B} và {C}{H} ⊥ {A}{B} ⇒ {B}{K} // {C}{H}.\n"
            f"   - {C}{K} ⊥ {A}{C} và {B}{H} ⊥ {A}{C} ⇒ {C}{K} // {B}{H}.\n"
            f"3. ⇒ Tứ giác {B}{H}{C}{K} là hình bình hành.\n"
            f"4. Hai đường chéo {B}{C} và {H}{K} cắt nhau tại trung điểm mỗi đường. Mà {I} là trung điểm {B}{C} ⇒ {I} là trung điểm {H}{K}.\n"
            f"Vậy {H}, {I}, {K} thẳng hàng (đpcm)."
        )
        return q, sol

    half_p = rng.randint(4, 30) * 2
    max_area = (half_p // 2) ** 2
    q = (
        f"Một hình chữ nhật có nửa chu vi bằng {half_p} cm (hai kích thước là x, y > 0). "
        f"Chứng minh diện tích hình chữ nhật không vượt quá {max_area} cm²."
    )
    sol = (
        f"Hướng phân tích: Dùng hằng đẳng thức (x - y)² ≥ 0 để đánh giá tích x · y.\n\n"
        f"Lời giải chi tiết:\n"
        f"1. Ta có x + y = {half_p} và diện tích S = x · y.\n"
        f"2. Vì (x - y)² ≥ 0 ⇔ (x + y)² ≥ 4xy ⇒ 4xy ≤ {half_p}² = {half_p * half_p} ⇒ xy ≤ {max_area}.\n"
        f"Dấu '=' xảy ra khi x = y = {half_p // 2} (cm). Vậy S ≤ {max_area} cm² (đpcm)."
    )
    return q, sol


def ensure_boxed_answer(text: str, fallback_ans: Optional[str] = None) -> str:
    if "\\boxed{" in text:
        return text
    if fallback_ans:
        return f"{text.strip()}\n\nĐáp số: \\boxed{{{fallback_ans}}}"
    m = re.search(r"(?:đáp án là|câu trả lời là|đáp số|kết quả là)[:\s]+([^\n.]+)", text, re.IGNORECASE)
    if m:
        ans = m.group(1).strip().rstrip(".")
        return f"{text.strip()}\n\nĐáp số: \\boxed{{{ans}}}"
    return text.strip()


def tokenize_and_pack(samples: List[Dict[str, str]], tokenizer, max_seq_len: int, out_path: str):
    """Tokenize theo lô cực nhanh bằng Rust tokenizer và nén thành 1 packed tensor int32."""
    prompt_texts = []
    full_texts = []

    for item in samples:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["question"]},
        ]
        p_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt_texts.append(p_txt)
        full_texts.append(p_txt + item["solution"] + tokenizer.eos_token)

    chunk_size = 2048
    token_chunks: List[torch.Tensor] = []
    offsets: List[int] = [0]
    prompt_lens: List[int] = []
    cur_offset = 0
    skipped = 0

    for start in tqdm(range(0, len(full_texts), chunk_size), desc=f"Tokenizing -> {os.path.basename(out_path)}"):
        p_enc = tokenizer(prompt_texts[start : start + chunk_size], add_special_tokens=False)["input_ids"]
        f_enc = tokenizer(full_texts[start : start + chunk_size], add_special_tokens=False)["input_ids"]

        for p_ids, f_ids in zip(p_enc, f_enc):
            if len(f_ids) > max_seq_len:
                f_ids = f_ids[:max_seq_len]
            p_len = min(len(p_ids), len(f_ids))
            if len(f_ids) - p_len < 2:
                skipped += 1
                continue
            t = torch.tensor(f_ids, dtype=torch.int32)
            token_chunks.append(t)
            cur_offset += len(f_ids)
            offsets.append(cur_offset)
            prompt_lens.append(p_len)

    packed = {
        "tokens": torch.cat(token_chunks, dim=0),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "prompt_lens": torch.tensor(prompt_lens, dtype=torch.int32),
    }
    torch.save(packed, out_path)
    print(f"[Pack] Đã lưu {len(prompt_lens):,} mẫu ({cur_offset:,} tokens) -> {out_path} (bỏ {skipped} mẫu lỗi)")


def build_datasets(cfg: BaseConfig):
    os.makedirs(os.path.dirname(cfg.train_tok_pt), exist_ok=True)
    all_samples: List[Dict[str, str]] = []
    eval_items: List[Dict[str, str]] = []

    rng_sft = random.Random(42)
    for _ in range(cfg.synthetic_samples):
        q, sol, _ = gen_synthetic_math(rng_sft)
        all_samples.append({"question": q, "solution": sol})

    rng_proof = random.Random(777)
    for _ in range(cfg.proof_samples):
        q, sol = gen_geometry_proof(rng_proof)
        all_samples.append({"question": q, "solution": sol})
    print(f"[DataPrep] Sinh {cfg.synthetic_samples:,} bài tính toán + {cfg.proof_samples:,} bài chứng minh hình.")

    if os.path.exists(cfg.custom_proofs_jsonl):
        added_custom = 0
        with open(cfg.custom_proofs_jsonl, "r", encoding="utf-8") as f_c:
            for line in f_c:
                row = json.loads(line)
                q, s = (row.get("question") or "").strip(), (row.get("solution") or "").strip()
                if q and s:
                    all_samples.append({"question": q, "solution": s})
                    added_custom += 1
        print(f"[DataPrep] Nạp thêm {added_custom:,} bài từ {cfg.custom_proofs_jsonl}.")

    rng_eval = random.Random(9999)
    for _ in range(cfg.eval_samples // 2):
        q, _, ans = gen_synthetic_math(rng_eval)
        eval_items.append({"question": q, "answer": ans, "source": "synthetic"})

    try:
        gsm = list(load_dataset("hllj/vi_gsm8k", split="train"))
        split_idx = max(0, len(gsm) - (cfg.eval_samples // 2))
        for row in gsm[:split_idx]:
            q = (row.get("question") or "").strip()
            exp = (row.get("explanation") or "").strip()
            ans = str(row.get("answer") or "").strip()
            if q and exp and ans:
                all_samples.append({"question": q, "solution": ensure_boxed_answer(exp, ans)})
        for row in gsm[split_idx:]:
            q = (row.get("question") or "").strip()
            ans = str(row.get("answer") or "").strip()
            if q and ans:
                eval_items.append({"question": q, "answer": ans, "source": "vi_gsm8k"})
        print(f"[DataPrep] Thêm {split_idx:,} train + {len(gsm) - split_idx} eval từ vi_gsm8k.")
    except Exception as e:
        print(f"[DataPrep] Cảnh báo vi_gsm8k: {e}")

    try:
        mcq = load_dataset("hllj/vi_grade_school_math_mcq", split="train")
        added = 0
        for row in mcq:
            q = (row.get("question") or "").strip()
            choices = row.get("choices")
            exp = (row.get("explanation") or "").strip()
            ans = str(row.get("answer") or "").strip()
            if not q or not exp:
                continue
            q_full = f"{q}\nCác lựa chọn: " + " | ".join(map(str, choices)) if isinstance(choices, list) and choices else q
            all_samples.append({"question": q_full, "solution": ensure_boxed_answer(exp, ans)})
            added += 1
        print(f"[DataPrep] Thêm {added:,} mẫu từ vi_grade_school_math_mcq.")
    except Exception as e:
        print(f"[DataPrep] Cảnh báo vi_grade_school_math_mcq: {e}")

    try:
        mm = load_dataset("5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated", split="train")
        added = 0
        for row in mm:
            q = (row.get("query_vi") or "").strip()
            r = (row.get("response_vi") or "").strip()
            if len(q) >= 10 and len(r) >= 15:
                all_samples.append({"question": q, "solution": ensure_boxed_answer(r)})
                added += 1
                if cfg.max_metamath_samples and added >= cfg.max_metamath_samples:
                    break
        print(f"[DataPrep] Thêm {added:,} mẫu từ MetaMathQA-vi.")
    except Exception as e:
        print(f"[DataPrep] Cảnh báo MetaMathQA-vi: {e}")

    with open(cfg.eval_jsonl, "w", encoding="utf-8") as f:
        for item in eval_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    random.Random(42).shuffle(all_samples)
    val_count = min(2000, max(500, len(all_samples) // 50))
    val_samples = all_samples[:val_count]
    train_samples = all_samples[val_count:]

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenize_and_pack(train_samples, tokenizer, cfg.max_seq_len, cfg.train_tok_pt)
    tokenize_and_pack(val_samples, tokenizer, cfg.max_seq_len, cfg.val_tok_pt)
    print(f"[DataPrep] Hoàn tất! Tập chấm điểm lưu tại {cfg.eval_jsonl} ({len(eval_items)} câu).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_metamath", type=int, default=BaseConfig.max_metamath_samples)
    args = parser.parse_args()

    cfg = BaseConfig()
    cfg.max_metamath_samples = args.max_metamath
    build_datasets(cfg)
