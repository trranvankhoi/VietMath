import argparse
import math
import os
import random
import shutil
import threading
import time
from contextlib import nullcontext
from typing import List

import torch
import torch.distributed as dist
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import BaseConfig, LoraConfigParams, TrainParams


class PackedTokenDataset(Dataset):
    """Đọc thẳng packed tensor từ RAM với chi phí O(1), không cần tokenize lại."""
    def __init__(self, pt_path: str):
        if not os.path.exists(pt_path):
            raise FileNotFoundError(f"Không tìm thấy {pt_path}. Hãy chạy python3 data_prep.py trước.")
        data = torch.load(pt_path, map_location="cpu", weights_only=True)
        self.tokens: torch.Tensor = data["tokens"]
        self.offsets: torch.Tensor = data["offsets"]
        self.prompt_lens: torch.Tensor = data["prompt_lens"]
        self.lengths: List[int] = (self.offsets[1:] - self.offsets[:-1]).tolist()

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, idx: int):
        start = int(self.offsets[idx])
        end = int(self.offsets[idx + 1])
        p_len = int(self.prompt_lens[idx])
        ids = self.tokens[start:end].long()
        labels = ids.clone()
        labels[:p_len] = -100
        return ids, labels


class MaxTokensBucketSampler(Sampler):
    """
    Gom các mẫu có độ dài gần nhau vào chung batch sao cho tổng token <= max_tokens.
    Giảm padding xuống <5% -> tăng tốc train GPU T4 lên ~2-2.5 lần!
    """
    def __init__(
        self,
        lengths: List[int],
        max_tokens: int,
        max_samples: int,
        world_size: int,
        rank: int,
        grad_accum_steps: int,
        seed: int = 42,
        shuffle: bool = True,
    ):
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.max_samples = max_samples
        self.world_size = world_size
        self.rank = rank
        self.grad_accum_steps = grad_accum_steps
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0
        self.batches = self._build_batches()

    def _build_batches(self) -> List[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            # Sắp xếp kèm nhiễu nhẹ để mỗi epoch đổi tổ hợp batch nhưng vẫn giữ đồng đều độ dài
            indices.sort(key=lambda i: self.lengths[i] + rng.randint(-12, 12))
        else:
            indices.sort(key=lambda i: self.lengths[i])

        batches: List[List[int]] = []
        cur_batch: List[int] = []
        cur_max_len = 0

        for idx in indices:
            l = self.lengths[idx]
            next_max = max(cur_max_len, l)
            if cur_batch and (len(cur_batch) + 1 > self.max_samples or (len(cur_batch) + 1) * next_max > self.max_tokens):
                batches.append(cur_batch)
                cur_batch = [idx]
                cur_max_len = l
            else:
                cur_batch.append(idx)
                cur_max_len = next_max

        if cur_batch:
            batches.append(cur_batch)

        if self.shuffle:
            rng.shuffle(batches)

        # Cắt tròn cho chia hết world_size * grad_accum_steps để các GPU không bao giờ lệch bước
        unit = self.world_size * self.grad_accum_steps
        keep = (len(batches) // unit) * unit
        if keep == 0 and len(batches) >= self.world_size:
            keep = (len(batches) // self.world_size) * self.world_size
        return batches[:keep]

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        self.batches = self._build_batches()

    def __iter__(self):
        for b in self.batches[self.rank :: self.world_size]:
            yield b

    def __len__(self) -> int:
        return len(self.batches) // self.world_size


def make_collate_fn(pad_id: int):
    def collate_fn(batch):
        max_len = max(x[0].size(0) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        for i, (ids, lbl) in enumerate(batch):
            n = ids.size(0)
            input_ids[i, :n] = ids
            attention_mask[i, :n] = 1
            labels[i, :n] = lbl

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    return collate_fn


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return True, rank, local_rank, world_size, torch.device("cuda", local_rank)
    if not torch.cuda.is_available():
        raise RuntimeError("Cần GPU để fine-tune Qwen2.5-Math-1.5B!")
    return False, 0, 0, 1, torch.device("cuda", 0)


def get_cosine_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


class AsyncHFUploader:
    """Đẩy LoRA lên Hugging Face ở luồng nền để GPU không bị dừng chờ mạng."""
    def __init__(self):
        self.token = os.environ.get("HF_WRITE_TOKEN", "")
        self.repo_id = os.environ.get("HF_REPO_ID", "")
        self._lock = threading.Lock()
        self._threads: List[threading.Thread] = []

    def upload_async(self, src_dir: str, subfolder: str):
        if not (self.token and self.repo_id and os.path.exists(src_dir)):
            return
        stage_dir = f"{src_dir}_upload_stage"
        if os.path.exists(stage_dir):
            shutil.rmtree(stage_dir, ignore_errors=True)
        shutil.copytree(src_dir, stage_dir)

        def _worker():
            with self._lock:
                try:
                    from huggingface_hub import HfApi
                    api = HfApi(token=self.token)
                    api.create_repo(repo_id=self.repo_id, repo_type="model", private=True, exist_ok=True)
                    api.upload_folder(
                        folder_path=stage_dir,
                        path_in_repo=subfolder,
                        repo_id=self.repo_id,
                        repo_type="model",
                    )
                    print(f">>> [HF Hub] Backup nền xong '{subfolder}' -> {self.repo_id}", flush=True)
                except Exception as e:
                    print(f">>> [HF Hub] Lỗi upload nền '{subfolder}': {e}", flush=True)
                finally:
                    shutil.rmtree(stage_dir, ignore_errors=True)

        t = threading.Thread(target=_worker, daemon=False)
        t.start()
        self._threads.append(t)

    def wait_all(self):
        for t in self._threads:
            t.join()


@torch.no_grad()
def evaluate(model, val_loader, device, is_ddp: bool, max_batches: int = 25) -> float:
    model.eval()
    total_loss, n = 0.0, 0
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(**batch)
        total_loss += out.loss.item()
        n += 1
    avg = total_loss / max(1, n)
    if is_ddp:
        t = torch.tensor([avg], device=device)
        dist.all_reduce(t, op=dist.ReduceOp.AVG)
        avg = t.item()
    model.train()
    return avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=TrainParams.epochs)
    parser.add_argument("--resume", type=str, default="", help="Thư mục LoRA checkpoint (vd: checkpoints/.../latest)")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    is_ddp, rank, local_rank, world_size, device = setup_ddp()
    is_master = rank == 0

    bcfg = BaseConfig()
    lcfg = LoraConfigParams()
    tcfg = TrainParams()
    tcfg.epochs = args.epochs
    torch.manual_seed(tcfg.seed + rank)

    tokenizer = AutoTokenizer.from_pretrained(bcfg.base_model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if is_master:
        print(f"[Load] Đang nạp {bcfg.base_model_id} (FP16 + SDPA)...", flush=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        bcfg.base_model_id,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)

    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    if args.resume and os.path.exists(args.resume):
        peft_model = PeftModel.from_pretrained(base_model, args.resume, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=lcfg.r,
            lora_alpha=lcfg.lora_alpha,
            lora_dropout=lcfg.lora_dropout,
            target_modules=lcfg.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(base_model, lora_cfg)

    if is_master:
        peft_model.print_trainable_parameters()

    train_ds = PackedTokenDataset(bcfg.train_tok_pt)
    val_ds = PackedTokenDataset(bcfg.val_tok_pt)
    collate_fn = make_collate_fn(tokenizer.pad_token_id)

    train_sampler = MaxTokensBucketSampler(
        train_ds.lengths, tcfg.max_tokens_per_batch, tcfg.max_batch_samples,
        world_size, rank, tcfg.grad_accum_steps, seed=tcfg.seed, shuffle=True,
    )
    val_sampler = MaxTokensBucketSampler(
        val_ds.lengths, tcfg.max_tokens_per_batch, tcfg.max_batch_samples,
        world_size, rank, 1, seed=tcfg.seed, shuffle=False,
    )

    # num_workers=0 vì đọc lát cắt RAM nhanh tức thì (tránh độ trễ IPC)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_fn, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate_fn, num_workers=0, pin_memory=True)

    steps_per_epoch = max(1, len(train_loader) // tcfg.grad_accum_steps)
    max_steps = steps_per_epoch * tcfg.epochs
    warmup_steps = max(20, int(max_steps * tcfg.warmup_ratio))

    model = DDP(peft_model, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else peft_model
    raw_model = peft_model

    optimizer = torch.optim.AdamW(
        [p for p in raw_model.parameters() if p.requires_grad],
        lr=tcfg.lr, weight_decay=tcfg.weight_decay, betas=(0.9, 0.95), fused=True,
    )
    scaler = torch.amp.GradScaler("cuda")

    start_step = 0
    best_val_loss = float("inf")
    state_file = os.path.join(args.resume, "trainer_state.pt") if args.resume else ""
    if state_file and os.path.exists(state_file):
        st = torch.load(state_file, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(st["optimizer"])
        scaler.load_state_dict(st["scaler"])
        start_step = st["step"]
        best_val_loss = st["best_val_loss"]
        if is_master:
            print(f"[Resume] Khôi phục từ step {start_step}/{max_steps}", flush=True)

    if is_master:
        print(
            f"[Train] GPUs={world_size} | Samples={len(train_ds):,} | "
            f"Micro-batches/epoch={len(train_loader):,} | Max steps={max_steps:,}",
            flush=True,
        )

    uploader = AsyncHFUploader() if is_master else None
    epoch = start_step // steps_per_epoch
    train_sampler.set_epoch(epoch)
    data_iter = iter(train_loader)

    # Nếu resume giữa epoch, tua nhanh data_iter tới đúng vị trí
    skip_batches = (start_step % steps_per_epoch) * tcfg.grad_accum_steps
    for _ in range(skip_batches):
        try:
            next(data_iter)
        except StopIteration:
            break

    t0 = time.time()
    seen_tokens = 0
    model.train()

    for step in range(start_step, max_steps):
        lr = get_cosine_lr(step, warmup_steps, max_steps, tcfg.lr, tcfg.lr * tcfg.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro_step in range(tcfg.grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                epoch += 1
                train_sampler.set_epoch(epoch)
                data_iter = iter(train_loader)
                batch = next(data_iter)

            seen_tokens += int(batch["attention_mask"].sum().item()) * world_size
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            sync_ctx = model.no_sync() if (is_ddp and micro_step < tcfg.grad_accum_steps - 1) else nullcontext()

            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(**batch)
                    loss = out.loss / tcfg.grad_accum_steps
                scaler.scale(loss).backward()
                accum_loss += loss.item()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if is_master and (step + 1) % tcfg.log_interval == 0:
            dt = time.time() - t0
            tok_sec = seen_tokens / max(dt, 1e-6)
            eta_min = (max_steps - step - 1) / max(tcfg.log_interval / max(dt, 1e-6), 1e-6) / 60.0
            print(
                f"step {step+1:4d}/{max_steps} | loss {accum_loss:.4f} | lr {lr:.2e} | "
                f"gnorm {grad_norm:.2f} | {tok_sec:,.0f} real-tok/s | ETA {eta_min:.1f} phút",
                flush=True,
            )
            t0 = time.time()
            seen_tokens = 0

        if (step + 1) % tcfg.eval_interval == 0 or (step + 1) == max_steps:
            val_loss = evaluate(model, val_loader, device, is_ddp, max_batches=tcfg.eval_batches)
            if is_master:
                print(f">>> [EVAL step {step+1}] val_loss={val_loss:.4f}", flush=True)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_dir = os.path.join(bcfg.out_dir, "best")
                    raw_model.save_pretrained(best_dir)
                    tokenizer.save_pretrained(best_dir)
                    uploader.upload_async(best_dir, "best")

        if is_master and ((step + 1) % tcfg.save_interval == 0 or (step + 1) == max_steps):
            latest_dir = os.path.join(bcfg.out_dir, "latest")
            raw_model.save_pretrained(latest_dir)
            tokenizer.save_pretrained(latest_dir)
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "step": step + 1,
                    "best_val_loss": best_val_loss,
                },
                os.path.join(latest_dir, "trainer_state.pt"),
            )
            uploader.upload_async(latest_dir, "latest")

    if is_master and uploader is not None:
        print("[HF Hub] Đang hoàn tất upload nền còn lại...", flush=True)
        uploader.wait_all()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
