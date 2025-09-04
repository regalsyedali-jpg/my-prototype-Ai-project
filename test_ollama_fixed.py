# test_ollama_fixed.py - Fixed Ollama Customer Support Test

import subprocess
import json
import time
from pathlib import Path

print("="*70)
print("OLLAMA CUSTOMER SUPPORT INTEGRATION TEST")
print("="*70)

# Check if Ollama is running using subprocess (more reliable)
def check_ollama():
    try:
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Ollama is running")
            # Parse the output to show models
            lines = result.stdout.strip().split('\n')
            if len(lines) > 1:
                print("Available models:")
                for line in lines[1:]:  # Skip header
                    if line.strip():
                        print(f"  - {line.split()[0]}")
            return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    return False

if not check_ollama():
    print("Please start Ollama first with: ollama serve")
    exit(1)

# Check if model exists
model_name = "llama3.2:3b"
print(f"\n📥 Checking for model: {model_name}")

result = subprocess.run(['ollama', 'list'], capture_output=True, text=True)
if model_name not in result.stdout:
    print(f"Model not found. Pulling {model_name}...")
    subprocess.run(['ollama', 'pull', model_name])
else:
    print(f"✅ Model {model_name} is available")

# Function to chat with Ollama using subprocess (more reliable)
def ollama_chat(prompt, system_prompt=""):
    """Chat with Ollama using command line interface"""
    
    # Combine system prompt and user prompt
    full_prompt = f"{system_prompt}\n\nUser: {prompt}\nAssistant:"
    
    # Use subprocess to call ollama
    try:
        result = subprocess.run(
            ['ollama', 'run', model_name, full_prompt],
            capture_output=True,
            text=True,
            timeout=30  # 30 second timeout
        )
        
        if result.returncode == 0:
            return result.stdout.strip()
        else:
            return f"Error: {result.stderr}"
    except subprocess.TimeoutExpired:
        return "Error: Response timeout"
    except Exception as e:
        return f"Error: {str(e)}"

# System prompt for customer support
SYSTEM_PROMPT = """You are a customer support agent for North Star AI company.
Be helpful, professional, and friendly. Keep responses concise (2-3 sentences max).

Company Information:
- Payment: We accept Visa, MasterCard, AmEx, PayPal, and bank transfers
- Shipping: Standard (3-5 days), Express (1-2 days), International (7-14 days)
- Returns: 30 days from purchase, original condition required
- Support: AI available 24/7, humans Monday-Friday 9AM-6PM EST"""

# Test scenarios
test_scenarios = [
    "What payment methods do you accept?",
    "How long does shipping take?",
    "Can I return an item I bought 3 weeks ago?",
    "Hello, I need help",
    "What are your business hours?"
]

print("\n" + "="*70)
print("TESTING CUSTOMER SUPPORT RESPONSES")
print("="*70)

response_times = []
successful_responses = 0

for i, question in enumerate(test_scenarios, 1):
    print(f"\n🧪 Test {i}: \"{question}\"")
    print("-" * 50)
    
    start_time = time.time()
    
    # Get response from Ollama
    response = ollama_chat(question, SYSTEM_PROMPT)
    
    generation_time = time.time() - start_time
    
    print(f"🤖 Response: {response[:200]}...")  # First 200 chars
    print(f"⏱️  Time: {generation_time:.2f} seconds")
    
    response_times.append(generation_time)
    
    # Check if response is appropriate
    if response and "Error:" not in response:
        if "I'm not capable" not in response and "don't have" not in response[:100]:
            successful_responses += 1
            print("✅ Quality: GOOD")
        else:
            print("⚠️  Quality: Generic AI response")
    else:
        print("❌ Quality: Failed to generate")

# Performance Summary
print("\n" + "="*70)
print("PERFORMANCE SUMMARY")
print("="*70)

if response_times:
    avg_time = sum(response_times) / len(response_times)
    success_rate = successful_responses / len(test_scenarios)
    
    print(f"✅ Successful responses: {successful_responses}/{len(test_scenarios)}")
    print(f"⏱️  Average response time: {avg_time:.2f} seconds")
    print(f"   Fastest: {min(response_times):.2f}s")
    print(f"   Slowest: {max(response_times):.2f}s")
    
    print("\n📊 INTEGRATION VERDICT:")
    if avg_time < 4.0 and success_rate >= 0.8:
        print("✅ READY FOR INTEGRATION")
        print("   - Response time acceptable")
        print("   - Quality is good")
        print("\n🚀 Next: Create integration module")
    elif avg_time < 6.0 and success_rate >= 0.6:
        print("⚠️  ACCEPTABLE WITH OPTIMIZATION")
        print("   - Consider response caching")
        print("   - May need prompt refinement")
    else:
        print("❌ NOT READY")
        print("   - Performance or quality issues")

print("\n" + "="*70)
print("TEST COMPLETE")
print("="*70)