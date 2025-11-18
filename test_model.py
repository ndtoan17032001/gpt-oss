"""
Simple test script for GPT-OSS model using Transformers
"""
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

print("Loading model and tokenizer...")
model_path = "gpt-oss-20b/original"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# Load model with CPU or auto device
try:
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        device_map="cpu",  # Use CPU
        low_cpu_mem_usage=True
    )
    print("Model loaded on CPU")
except Exception as e:
    print(f"Error loading model: {e}")
    print("\nTrying with auto device map...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype="auto",
        device_map="auto",
        low_cpu_mem_usage=True
    )

# Test prompt
messages = [
    {"role": "user", "content": "What is the capital of Vietnam?"},
]

# Tokenize
print("\nGenerating response...")
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt"
)

# Generate
with torch.no_grad():
    outputs = model.generate(
        inputs,
        max_new_tokens=100,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

# Decode
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("\nResponse:")
print(response)
