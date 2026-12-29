import os

HF_TOKEN = "hf_token_quyen_WRITE_cua_ban"
HF_REPO  = "ten_hf_cua_ban/Qwen25-Math-1.5B-Viet"

os.environ["HF_TOKEN"] = HF_TOKEN
os.environ["HF_WRITE_TOKEN"] = HF_TOKEN
os.environ["HF_REPO_ID"] = HF_REPO

!git clone https://github.com/trranvankhoi/TrainAI.git /kaggle/working/TrainAI
%cd /kaggle/working/TrainAI
!pip install -q -r requirements.txt

# 1. Tạo dữ liệu + pre-tokenize siêu tốc (~1-2 phút)
!python3 data_prep.py

# 2. Fine-tune LoRA tối ưu tốc độ trên 2x GPU T4 (~1.5 giờ, tự backup nền lên HF)
!PYTHONUNBUFFERED=1 torchrun --nproc_per_node=2 train_lora.py

# 3. Chấm điểm Batched Eval (~40 giây) & Thử giải toán chứng minh
!python3 infer.py --eval
!python3 infer.py --question "Từ điểm M ngoài đường tròn (O), kẻ tiếp tuyến MA và cát tuyến MBC. Chứng minh MA^2 = MB * MC."
