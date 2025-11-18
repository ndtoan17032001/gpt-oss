"""
Test GPT-OSS model with Ollama local server
Make sure Ollama is running and gpt-oss:20b model is pulled
"""
from openai import OpenAI

# Point to local Ollama server
client = OpenAI(
    base_url='http://localhost:11434/v1',
    api_key='ollama',  # required but unused
)

print("Testing GPT-OSS 20B model via Ollama...")
print("-" * 50)

# Test prompts
test_prompts = [
    "What is the capital of Vietnam?",
    "Write a simple Python function to calculate factorial",
    "Explain what is a binary search tree"
]

for prompt in test_prompts:
    print(f"\n📝 Prompt: {prompt}")
    print("-" * 50)
    
    try:
        response = client.chat.completions.create(
            model='gpt-oss:20b',
            messages=[
                {'role': 'user', 'content': prompt}
            ],
            temperature=0.7,
            max_tokens=200
        )
        
        answer = response.choices[0].message.content
        print(f"🤖 Response:\n{answer}")
        print("-" * 50)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nMake sure:")
        print("1. Ollama is running")
        print("2. Model is pulled: ollama pull gpt-oss:20b")
        break

print("\n✅ Test completed!")
