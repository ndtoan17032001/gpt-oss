# 🎓 HƯỚNG DẪN FINE-TUNING GPT-OSS 20B

## 📋 Tổng quan

Fine-tuning GPT-OSS 20B cho phép bạn tùy chỉnh model theo nhu cầu cụ thể:
- Customer support chatbot
- Code generation chuyên biệt  
- Domain-specific Q&A (y tế, luật, tài chính...)
- Dịch thuật chuyên ngành
- Và nhiều ứng dụng khác!

## 🖥️ Yêu cầu hệ thống

### Tối thiểu:
- GPU: 16GB VRAM (RTX 4080, RTX 3090, V100)
- RAM: 32GB
- Storage: 50GB trống

### Khuyến nghị:
- GPU: 24GB+ VRAM (RTX 4090, A5000, A100)
- RAM: 64GB
- Storage: 100GB SSD

### Miễn phí:
- Google Colab (Free tier): Tesla T4 15GB
- Kaggle Notebooks: P100 16GB
- Google Colab Pro: A100 40GB ($10/tháng)

## 📦 Cài đặt

### Bước 1: Cài đặt dependencies

```bash
# Cài đặt UV (package manager nhanh)
pip install uv

# Cài đặt các thư viện cần thiết
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
uv pip install transformers accelerate bitsandbytes
uv pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
uv pip install trl datasets
```

### Bước 2: Tạo dữ liệu training

```bash
python create_training_data.py
```

Chọn option:
1. **Tạo file mẫu**: Dữ liệu demo để test nhanh
2. **Thêm dữ liệu tùy chỉnh**: Nhập dữ liệu của bạn
3. **Cả hai**: Vừa có demo vừa có data riêng

## 🚀 Bắt đầu Fine-tuning

### Cách 1: Chạy script Python

```bash
python finetune_gpt_oss_20b.py
```

### Cách 2: Google Colab (miễn phí)

1. Mở notebook: `examples/reinforcement-fine-tuning.ipynb`
2. Upload lên Google Colab
3. Runtime > Change runtime type > T4 GPU
4. Chạy từng cell

### Cách 3: Tùy chỉnh hyperparameters

Mở file `finetune_gpt_oss_20b.py` và chỉnh:

```python
# Tăng rank = model thông minh hơn (nhưng tốn RAM)
LORA_RANK = 32  # Default: 16

# Tăng epochs = training lâu hơn, học nhiều hơn
EPOCHS = 5  # Default: 3

# Giảm batch size nếu out of memory
BATCH_SIZE = 1  # Default: 2

# Tăng learning rate nếu model học chậm
LEARNING_RATE = 5e-4  # Default: 2e-4
```

## 📊 Format dữ liệu training

### JSONL (khuyến nghị)
Mỗi dòng là 1 JSON object:

```jsonl
{"instruction": "Viết hàm Python tính giai thừa", "output": "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n-1)"}
{"instruction": "Thủ đô Việt Nam là gì?", "output": "Thủ đô của Việt Nam là Hà Nội"}
```

### JSON Array
```json
[
  {
    "instruction": "Câu hỏi 1",
    "output": "Trả lời 1"
  },
  {
    "instruction": "Câu hỏi 2", 
    "output": "Trả lời 2"
  }
]
```

### CSV (cần convert)
```python
import pandas as pd
import json

df = pd.read_csv('data.csv')
data = df.to_dict('records')

with open('training_data.jsonl', 'w', encoding='utf-8') as f:
    for item in data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')
```

## ⚙️ Tối ưu hóa

### Giảm VRAM usage

1. **Giảm MAX_SEQ_LENGTH**
```python
MAX_SEQ_LENGTH = 1024  # Thay vì 2048
```

2. **Tăng GRADIENT_ACCUMULATION**
```python
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
```

3. **Bật 4-bit quantization**
```python
LOAD_IN_4BIT = True
```

### Tăng tốc độ training

1. **Dùng BF16** (nếu GPU hỗ trợ)
```python
MODEL_NAME = "unsloth/gpt-oss-20b-BF16"
```

2. **Tăng batch size**
```python
BATCH_SIZE = 4  # Nếu có đủ VRAM
```

3. **Giảm logging**
```python
logging_steps = 10  # Thay vì 1
```

## 📈 Monitoring

### Xem training progress

Training sẽ in ra:
```
Step 10/100 | Loss: 2.345 | Learning rate: 2e-4
Step 20/100 | Loss: 2.123 | Learning rate: 1.8e-4
```

Loss giảm dần = model đang học tốt

### TensorBoard (optional)

```bash
# Trong finetune script, thêm:
from transformers import TrainerCallback

# Xem logs
tensorboard --logdir=./gpt-oss-20b-finetuned/runs
```

## 💾 Sử dụng model đã fine-tune

### Cách 1: Python

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./gpt-oss-20b-finetuned",
    max_seq_length=2048,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

# Test
prompt = "Your instruction here"
inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0]))
```

### Cách 2: Convert sang GGUF cho Ollama

```bash
# Cài llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp

# Convert
python convert_hf_to_gguf.py ../gpt-oss-20b-finetuned --outfile gpt-oss-custom.gguf

# Quantize (optional - giảm size)
./llama-quantize gpt-oss-custom.gguf gpt-oss-custom-q4.gguf Q4_K_M

# Import vào Ollama
ollama create my-custom-model -f Modelfile
```

Modelfile:
```
FROM ./gpt-oss-custom-q4.gguf
PARAMETER temperature 0.7
PARAMETER top_p 0.9
```

### Cách 3: Deploy API server

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# Load model (once at startup)
model, tokenizer = FastLanguageModel.from_pretrained(...)

class Query(BaseModel):
    prompt: str
    max_tokens: int = 256

@app.post("/generate")
async def generate(query: Query):
    inputs = tokenizer([query.prompt], return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=query.max_tokens)
    result = tokenizer.decode(outputs[0])
    return {"response": result}

# Run: uvicorn api:app --host 0.0.0.0 --port 8000
```

## 🐛 Xử lý lỗi

### Out of Memory (OOM)

```python
# Giảm batch size
BATCH_SIZE = 1

# Giảm sequence length  
MAX_SEQ_LENGTH = 512

# Giảm LoRA rank
LORA_RANK = 8

# Bật gradient checkpointing (đã bật mặc định)
use_gradient_checkpointing = "unsloth"
```

### Model không học (loss không giảm)

```python
# Tăng learning rate
LEARNING_RATE = 5e-4

# Tăng epochs
EPOCHS = 5

# Kiểm tra data quality
# - Đảm bảo instruction rõ ràng
# - Output chính xác và nhất quán
# - Đủ đa dạng (>50 samples)
```

### Loss dao động nhiều

```python
# Giảm learning rate
LEARNING_RATE = 1e-4

# Tăng batch size
BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 2

# Thêm warmup steps
WARMUP_STEPS = 10
```

### Overfitting (loss train giảm nhưng val tăng)

```python
# Thêm dữ liệu training
# Giảm epochs
EPOCHS = 2

# Thêm dropout
LORA_DROPOUT = 0.05

# Early stopping (tự động dừng khi không cải thiện)
```

## 📚 Best Practices

### 1. Chuẩn bị dữ liệu tốt

- **Số lượng**: Tối thiểu 50 samples, khuyến nghị 500+
- **Chất lượng**: Instruction rõ ràng, output chính xác
- **Đa dạng**: Cover nhiều cases khác nhau
- **Cân bằng**: Tránh bias về một topic

### 2. Start small

- Test với 10-20 samples trước
- Kiểm tra model có học không
- Rồi mới scale lên full dataset

### 3. Hyperparameter tuning

Thử nghiệm:
```python
# Learning rate: [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4]
# LoRA rank: [8, 16, 32, 64]
# Epochs: [1, 2, 3, 5]
```

### 4. Validation

- Giữ 10-20% data để validate
- So sánh base model vs fine-tuned
- Test nhiều cases khác nhau

### 5. Documentation

Ghi lại:
- Hyperparameters đã dùng
- Dataset size & quality
- Training time & loss
- Evaluation results
- Use cases & limitations

## 🎯 Ví dụ Use Cases

### 1. Customer Support Bot

```jsonl
{"instruction": "Làm thế nào để đổi mật khẩu?", "output": "Để đổi mật khẩu:\n1. Vào Settings\n2. Chọn Security\n3. Click Change Password\n4. Nhập mật khẩu cũ và mới\n5. Click Save"}
{"instruction": "Tôi quên mật khẩu", "output": "Click vào 'Forgot Password' ở trang login. Nhập email đã đăng ký, chúng tôi sẽ gửi link reset mật khẩu."}
```

### 2. Code Assistant

```jsonl
{"instruction": "Viết API Flask đơn giản", "output": "from flask import Flask\n\napp = Flask(__name__)\n\n@app.route('/')\ndef home():\n    return 'Hello World!'\n\nif __name__ == '__main__':\n    app.run(debug=True)"}
```

### 3. Domain Expert (Y tế)

```jsonl
{"instruction": "Triệu chứng của COVID-19?", "output": "Triệu chứng phổ biến:\n- Sốt cao\n- Ho khan\n- Mệt mỏi\n- Mất vị giác/khứu giác\n\nNếu có triệu chứng, hãy test và cách ly."}
```

## 📞 Support & Resources

- **Documentation**: [GPT-OSS Docs](https://gpt-oss.com)
- **Cookbook**: [OpenAI Cookbook](https://cookbook.openai.com/topic/gpt-oss)
- **Unsloth Docs**: [docs.unsloth.ai](https://docs.unsloth.ai)
- **Issues**: [GitHub Issues](https://github.com/openai/gpt-oss/issues)

## 🎉 Kết luận

Bạn đã sẵn sàng để fine-tune GPT-OSS 20B!

**Workflow:**
1. ✅ Tạo training data: `python create_training_data.py`
2. ✅ Fine-tune model: `python finetune_gpt_oss_20b.py`  
3. ✅ Test & deploy model đã train

**Tips cuối:**
- Bắt đầu với dataset nhỏ để test
- Monitor loss, đảm bảo giảm dần
- Validate kỹ trước khi deploy
- Document mọi thứ để reproduce

Chúc bạn training thành công! 🚀
