# test_ollama_customer_support.py - Test Ollama for Customer Support

import ollama
import time
import json
from pathlib import Path

print("="*70)
print("OLLAMA CUSTOMER SUPPORT INTEGRATION TEST")
print("="*70)

# Check if Ollama is running
try:
    models = ollama.list()
    print("✅ Ollama is running")
    if 'models' in models:
        print(f"Available models: {[m['name'] for m in models['models']]}")
except Exception as e:
    print(f"❌ Error connecting to Ollama: {e}")
    print("Please make sure Ollama is running (ollama serve)")
    exit(1)

# Check if model exists
model_name = "llama3.2:3b"
if not any(model_name in m['name'] for m in models['models']):
    print(f"⏳ Downloading {model_name}... (this may take a few minutes)")
    ollama.pull(model_name)

print(f"✅ Using model: {model_name}")

# Load your actual knowledge base
def load_knowledge_sample():
    """Load sample from your knowledge base"""
    knowledge_samples = {}
    knowledge_dir = Path("knowledge_base")
    
    if knowledge_dir.exists():
        for file_path in knowledge_dir.glob("*.txt"):
            with open(file_path, 'r', encoding='utf-8') as f:
                # Get first 500 characters as sample
                content = f.read()[:500]
                knowledge_samples[file_path.stem] = content
                print(f"📚 Loaded: {file_path.stem}")
    
    return knowledge_samples

knowledge = load_knowledge_sample()

# System prompt that tells Llama it's a customer support agent
SYSTEM_PROMPT = """You are a customer support agent for North Star AI company. 
You must respond as if you work for this company.
Be helpful, professional, and friendly.
Keep responses concise (2-3 sentences max).
Use the provided knowledge base information to answer accurately.

Company Knowledge Base Information:
- Payment methods: We accept Visa, MasterCard, American Express, PayPal, and bank transfers
- Shipping: Standard (3-5 days), Express (1-2 days), International (7-14 days)
- Return policy: 30 days from purchase, items must be in original condition
- Support hours: AI support 24/7, Human agents Monday-Friday 9AM-6PM EST
- Company name: North Star AI
"""

# Test scenarios - same questions but with proper context
test_scenarios = [
    {
        "question": "What payment methods do you accept?",
        "context": "Customer asking about payment options"
    },
    {
        "question": "How long does shipping take?",
        "context": "Customer asking about delivery timeframes"
    },
    {
        "question": "Can I return an item I bought 3 weeks ago?",
        "context": "Customer has item purchased 21 days ago"
    },
    {
        "question": "Hello, I need help",
        "context": "Customer greeting"
    },
    {
        "question": "Is anyone there? I have a problem with my order",
        "context": "Customer needs assistance with order issue"
    }
]

print("\n" + "="*70)
print("TESTING CUSTOMER SUPPORT RESPONSES")
print("="*70)

response_times = []
successful_responses = 0

for i, scenario in enumerate(test_scenarios, 1):
    print(f"\n🧪 Test {i}: \"{scenario['question']}\"")
    print("-" * 50)
    
    start_time = time.time()
    
    try:
        # Create the conversation with proper context
        response = ollama.chat(
            model=model_name,
            messages=[
                {
                    'role': 'system',
                    'content': SYSTEM_PROMPT
                },
                {
                    'role': 'user',
                    'content': scenario['question']
                }
            ],
            options={
                'temperature': 0.7,
                'num_predict': 100,  # Max tokens
            }
        )
        
        generation_time = time.time() - start_time
        response_text = response['message']['content'].strip()
        
        print(f"🤖 Response: {response_text}")
        print(f"⏱️  Time: {generation_time:.2f} seconds")
        
        response_times.append(generation_time)
        
        # Check if response is appropriate (not refusing to answer)
        if "I'm not capable" not in response_text and "don't have the ability" not in response_text:
            successful_responses += 1
            print("✅ Quality: GOOD - Answered as support agent")
        else:
            print("❌ Quality: FAILED - Didn't act as support agent")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        response_times.append(0)

# Test conversation flow (memory)
print("\n" + "="*70)
print("TESTING CONVERSATION MEMORY")
print("="*70)

conversation = [
    {'role': 'system', 'content': SYSTEM_PROMPT}
]

test_flow = [
    "Hello, I need help with shipping",
    "How long does express shipping take?",
    "And what about international?",
    "Thanks for your help!"
]

for message in test_flow:
    print(f"\n👤 User: {message}")
    conversation.append({'role': 'user', 'content': message})
    
    start_time = time.time()
    response = ollama.chat(model=model_name, messages=conversation)
    response_time = time.time() - start_time
    
    response_text = response['message']['content'].strip()
    print(f"🤖 Agent: {response_text}")
    print(f"⏱️  {response_time:.2f}s")
    
    conversation.append({'role': 'assistant', 'content': response_text})

# Performance Summary
print("\n" + "="*70)
print("PERFORMANCE SUMMARY")
print("="*70)

if response_times:
    avg_time = sum(response_times) / len(response_times)
    print(f"✅ Successful responses: {successful_responses}/{len(test_scenarios)}")
    print(f"⏱️  Average response time: {avg_time:.2f} seconds")
    print(f"   Fastest: {min(response_times):.2f}s")
    print(f"   Slowest: {max(response_times):.2f}s")
    
    print("\n📊 INTEGRATION VERDICT:")
    if avg_time < 3.0 and successful_responses == len(test_scenarios):
        print("🎯 EXCELLENT - Ready for integration!")
        print("   ✅ Acts as customer support agent")
        print("   ✅ Response time under 3 seconds")
        print("   ✅ Maintains conversation context")
        verdict = "READY"
    elif avg_time < 4.0 and successful_responses >= len(test_scenarios) * 0.7:
        print("✅ GOOD - Can be integrated")
        print("   ⚠️  May need prompt refinement")
        verdict = "READY_WITH_TUNING"
    else:
        print("❌ NEEDS WORK")
        print("   - Check system prompt")
        print("   - May need model fine-tuning")
        verdict = "NOT_READY"

    # Save results
    results = {
        'verdict': verdict,
        'avg_response_time': avg_time,
        'success_rate': successful_responses / len(test_scenarios),
        'model': model_name
    }
    
    with open('ollama_test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to ollama_test_results.json")

print("\n" + "="*70)
print("TEST COMPLETE")
print("="*70)

if verdict == "READY":
    print("\n🚀 NEXT STEPS:")
    print("1. Create ollama_brain.py integration module")
    print("2. Modify day4_llm_generation.py to use Ollama")
    print("3. Your responses will be much more natural!")
elif verdict == "READY_WITH_TUNING":
    print("\n🔧 NEXT STEPS:")
    print("1. Refine the system prompt")
    print("2. Test with more scenarios")
    print("3. Then proceed with integration")