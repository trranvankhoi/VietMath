from dataclasses import dataclass, field
from typing import List


@dataclass
class BaseConfig:
    base_model_id: str = "Qwen/Qwen2.5-Math-1.5B-Instruct"
    max_seq_len: int = 1024

    train_tok_pt: str = "data/sft_train_tok.pt"
    val_tok_pt: str = "data/sft_val_tok.pt"
    eval_jsonl: str = "data/math_eval.jsonl"
    custom_proofs_jsonl: str = "data/custom_proofs.jsonl"
    out_dir: str = "checkpoints/qwen25_math_1.5b_vi_lora"

    max_metamath_samples: int = 100_000
    synthetic_samples: int = 25_000
    proof_samples: int = 15_000
    eval_samples: int = 300


@dataclass
class LoraConfigParams:
    r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )


@dataclass
class TrainParams:
    # Dynamic token-budget batching: tối ưu đầy VRAM T4 & giảm padding <5%
    max_tokens_per_batch: int = 2560
    max_batch_samples: int = 16
    grad_accum_steps: int = 8   # ~2560 * 2 GPUs * 8 = ~40,960 tokens / optimizer step
    epochs: int = 1
    lr: float = 2e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 25
    save_interval: int = 250
    log_interval: int = 10
    seed: int = 42


SYSTEM_PROMPT: str = (
    "Bạn là trợ lý AI chuyên giải toán bằng tiếng Việt. "
    "Với bài toán tính toán, hãy trình bày từng bước và kết thúc bằng \\boxed{kết_quả}. "
    "Với bài toán chứng minh, hãy nêu hướng phân tích, chỉ rõ đường phụ cần kẻ (nếu có) và lập luận chặt chẽ từng bước."
)
