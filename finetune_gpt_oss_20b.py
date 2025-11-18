"""
Fine-tuning GPT-OSS 20B với dữ liệu tùy chỉnh
Sử dụng Unsloth để training nhanh và tiết kiệm VRAM

Yêu cầu:
- GPU với ít nhất 16GB VRAM (hoặc 24GB recommended)
- hoặc dùng Google Colab miễn phí
"""

import os
import json
from pathlib import Path
import torch
from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported

# ============= CẤU HÌNH =============

# Model config
MODEL_NAME = "unsloth/gpt-oss-20b"  # hoặc "unsloth/gpt-oss-20b-BF16" cho H100
MAX_SEQ_LENGTH = 2048  # Tăng nếu có nhiều RAM
LOAD_IN_4BIT = True    # False nếu có GPU 80GB+

# LoRA config (giảm VRAM 60% mà vẫn giữ accuracy)
LORA_RANK = 16         # 8, 16, 32, 64, 128 - số càng lớn càng thông minh nhưng chậm hơn
LORA_ALPHA = 32        # thường = rank * 2
LORA_DROPOUT = 0       # 0 tối ưu, hoặc 0.05

# Training config
OUTPUT_DIR = "./gpt-oss-20b-finetuned"
EPOCHS = 3
BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 2e-4
WARMUP_STEPS = 5
MAX_GRAD_NORM = 0.3

# Data config - đường dẫn file training data
TRAIN_DATA_FILE = "training_data.jsonl"  # hoặc .json

# ============= NẠP MODEL =============

print("🚀 Đang nạp model GPT-OSS 20B...")
print(f"📊 Config: LoRA rank={LORA_RANK}, 4-bit={LOAD_IN_4BIT}")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,  # Auto detect
    load_in_4bit=LOAD_IN_4BIT,
    offload_embedding=True,  # Giảm 1GB VRAM
)

print("✅ Model đã nạp xong!")

# ============= THÊM LoRA ADAPTERS =============

print("🔧 Đang thêm LoRA adapters...")

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_RANK,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    use_gradient_checkpointing="unsloth",  # Giảm VRAM
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
)

print("✅ LoRA adapters đã sẵn sàng!")

# ============= CHUẨN BỊ DỮ LIỆU =============

print(f"📚 Đang nạp dữ liệu từ {TRAIN_DATA_FILE}...")

def load_training_data(file_path):
    """
    Nạp dữ liệu training từ file JSON/JSONL
    
    Format JSONL (mỗi dòng là 1 JSON object):
    {"instruction": "Viết code Python in Hello World", "output": "print('Hello World')"}
    {"instruction": "Tính 2+2", "output": "2 + 2 = 4"}
    
    hoặc JSON array:
    [
        {"instruction": "...", "output": "..."},
        {"instruction": "...", "output": "..."}
    ]
    """
    data = []
    
    if not Path(file_path).exists():
        print(f"⚠️  File {file_path} không tồn tại!")
        print("📝 Tạo dữ liệu mẫu...")
        
        # Tạo dữ liệu mẫu
        sample_data = [
            {
                "instruction": "Viết code Python in ra 'Hello World'",
                "output": "```python\nprint('Hello World')\n```"
            },
            {
                "instruction": "Tính tổng của 15 và 27",
                "output": "15 + 27 = 42"
            },
            {
                "instruction": "Giải thích khái niệm Machine Learning",
                "output": "Machine Learning (Học máy) là một nhánh của trí tuệ nhân tạo cho phép máy tính học từ dữ liệu mà không cần lập trình tường minh. Máy tính sẽ tìm ra các pattern và đưa ra dự đoán dựa trên dữ liệu đã học."
            },
        ]
        
        # Lưu file mẫu
        with open(file_path, 'w', encoding='utf-8') as f:
            for item in sample_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        data = sample_data
        print(f"✅ Đã tạo {len(data)} mẫu dữ liệu!")
    else:
        # Nạp từ file
        with open(file_path, 'r', encoding='utf-8') as f:
            if file_path.endswith('.jsonl'):
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
            else:
                data = json.load(f)
    
    return data

# Nạp dữ liệu
training_data = load_training_data(TRAIN_DATA_FILE)
print(f"✅ Đã nạp {len(training_data)} mẫu training!")

# Định dạng dữ liệu cho Harmony format
alpaca_prompt = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{}

### Response:
{}"""

EOS_TOKEN = tokenizer.eos_token

def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    outputs = examples["output"]
    texts = []
    for instruction, output in zip(instructions, outputs):
        text = alpaca_prompt.format(instruction, output) + EOS_TOKEN
        texts.append(text)
    return {"text": texts}

# Chuyển sang Dataset format
dataset = Dataset.from_list(training_data)
dataset = dataset.map(formatting_prompts_func, batched=True)

print(f"📊 Dataset có {len(dataset)} samples")
print(f"📝 Ví dụ đầu tiên:\n{dataset[0]['text'][:200]}...")

# ============= TRAINING =============

print("\n🏃 Bắt đầu fine-tuning...")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_num_proc=2,
    packing=False,
    args=TrainingArguments(
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        warmup_steps=WARMUP_STEPS,
        max_steps=-1,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir=OUTPUT_DIR,
        save_strategy="epoch",
        save_total_limit=3,
    ),
)

# Training!
trainer_stats = trainer.train()

print("\n✅ Fine-tuning hoàn tất!")
print(f"📊 Training stats: {trainer_stats}")

# ============= LƯU MODEL =============

print(f"\n💾 Đang lưu model vào {OUTPUT_DIR}...")

# Lưu model và tokenizer
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("✅ Model đã được lưu!")

# Lưu thêm LoRA adapters riêng
lora_dir = f"{OUTPUT_DIR}/lora_adapters"
model.save_pretrained(lora_dir)
print(f"✅ LoRA adapters đã lưu tại: {lora_dir}")

# ============= TEST MODEL =============

print("\n🧪 Test model với câu hỏi mẫu...")

FastLanguageModel.for_inference(model)  # Enable native 2x faster inference

test_instruction = "Viết code Python tính giai thừa"
prompt = alpaca_prompt.format(test_instruction, "")

inputs = tokenizer([prompt], return_tensors="pt").to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    use_cache=True,
    temperature=0.7,
    top_p=0.9
)

result = tokenizer.batch_decode(outputs)
print("\n" + "="*60)
print("📝 Câu hỏi:", test_instruction)
print("🤖 Trả lời:")
print(result[0].split("### Response:")[1].replace(EOS_TOKEN, ""))
print("="*60)

# ============= HƯỚNG DẪN SỬ DỤNG =============

print("""
🎉 HOÀN TẤT! Model đã được fine-tune thành công!

📂 Model đã lưu tại: {output_dir}

🚀 Cách sử dụng model:

1. Nạp model đã fine-tune:
```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="{output_dir}",
    max_seq_length=2048,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
```

2. Test model:
```python
instruction = "Câu hỏi của bạn"
prompt = alpaca_prompt.format(instruction, "")
inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0]))
```

3. Hoặc chạy với Ollama:
- Convert model sang GGUF format
- Import vào Ollama: ollama create my-model -f Modelfile

📚 Thêm dữ liệu training:
- Chỉnh sửa file: {data_file}
- Format: {{"instruction": "...", "output": "..."}}
- Mỗi dòng là 1 JSON object (JSONL format)

⚙️ Điều chỉnh hyperparameters:
- LORA_RANK: Tăng để model thông minh hơn (tốn RAM hơn)
- EPOCHS: Số vòng training (3-5 epochs thường đủ)
- LEARNING_RATE: 2e-4 đến 5e-5
- BATCH_SIZE: Tùy GPU (1-4 cho GPU 16GB)

💡 Tips:
- Dùng GPU có ít nhất 16GB VRAM
- Miễn phí trên Google Colab (Tesla T4 15GB)
- Giảm MAX_SEQ_LENGTH nếu out of memory
- Tăng GRADIENT_ACCUMULATION nếu BATCH_SIZE nhỏ

🐛 Lỗi thường gặp:
- Out of memory: Giảm BATCH_SIZE hoặc MAX_SEQ_LENGTH
- Model không học: Tăng LEARNING_RATE hoặc EPOCHS
- Overfitting: Thêm dữ liệu hoặc giảm EPOCHS
""".format(
    output_dir=OUTPUT_DIR,
    data_file=TRAIN_DATA_FILE
))
