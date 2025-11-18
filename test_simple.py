"""
Simple test for GPT-OSS 20B with Ollama
Run after: ollama pull gpt-oss:20b
"""
from openai import OpenAI

# Connect to Ollama
client = OpenAI(
    base_url='http://localhost:11434/v1',
    api_key='ollama',
)

print("🤖 Testing GPT-OSS 20B via Ollama\n")

# Simple test
prompt = input("Enter your question (or press Enter for default): ").strip()
if not prompt:
    prompt = "What is the capital of Vietnam? Explain in 2-3 sentences."

print(f"\n💬 Question: {prompt}\n")
print("🔄 Generating response...\n")

try:
    response = client.chat.completions.create(
        model='gpt-oss:20b',
        messages=[
            {'role': 'user', 'content': prompt}
        ],
        temperature=0.7,
        max_tokens=500,
        stream=True  # Stream the response
    )
    
    print("📝 Response:")
    print("-" * 60)
    
    for chunk in response:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end='', flush=True)
    
    print("\n" + "-" * 60)
    print("\n✅ Done!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("\n⚠️ Make sure:")
    print("  1. Ollama is running")
    print("  2. Model is loaded: ollama pull gpt-oss:20b")
    print("  3. Try: ollama list (to see available models)")
