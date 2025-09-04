# test_natural_voice.py
from enhanced_tts_manager import EnhancedHybridTTS

# Test the natural voice
tts = EnhancedHybridTTS()

# Test different lengths
test_phrases = [
    "Hello, welcome to North Star AI.",
    "Our customer support team is here to help you 24/7 with any questions you may have.",
    "Thank you for calling. Have a wonderful day!"
]

print("🎤 Testing natural voice...")
print("Available voices:")
tts.list_available_voices()

for phrase in test_phrases:
    print(f"\nTesting: {phrase}")
    tts.speak_smart(phrase, user_input_duration=3.0)
    
print("\n✅ Test complete!")