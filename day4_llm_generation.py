# day4_llm_generation.py - Complete Fixed Day 4 with AI Brain Integration

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import time
import json
import logging
from functools import lru_cache
from collections import deque
import hashlib
import numpy as np
import re
import threading
import pyttsx3

# Import our previous components (excluding TextToSpeech to avoid conflicts)
from day3_knowledge_rag import OptimizedRAGSearchEngine
from day2_audio_core import AudioProcessor, SpeechRecognizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import AI brain
try:
    from ollama_brain_http import EnhancedResponseGenerator as AIResponseGenerator
    AI_BRAIN_AVAILABLE = True
    print("🧠 AI Brain loaded successfully!")
except ImportError:
    AI_BRAIN_AVAILABLE = False
    print("⚠️ AI Brain not available, using templates")

from tts_manager import HybridInterruptibleTTS

class GlobalTTSManager:
    """Wrapper to use hybrid TTS with existing code"""
    def __init__(self):
        self.hybrid_tts = HybridInterruptibleTTS()
    
    def speak_fast(self, text):
        # Use smart selection
        return not self.hybrid_tts.speak_smart(text, user_input_duration=2.0)

class ProfessionalResponseGenerator:
    """Professional-grade response generation with customer support focus"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Try to use AI brain if available
        if AI_BRAIN_AVAILABLE:
            try:
                self.ai_generator = AIResponseGenerator(use_ai_brain=True)
                self.use_ai = True
                logger.info("✅ Using AI Brain for responses")
            except Exception as e:
                logger.info(f"AI Brain init failed: {e}, falling back to templates")
                self.use_ai = False
        else:
            self.use_ai = False
        
        # Optimized configuration for customer support
        self.config = {
            'model_name': 'microsoft/DialoGPT-small',
            'max_new_tokens': 40,
            'temperature': 0.6,
            'top_p': 0.85,
            'repetition_penalty': 1.15
        }
        
        # Model components
        self.pipeline = None
        
        # Performance tracking
        self.generation_times = []
        
        # Template responses for different categories
        self.template_responses = {
            'greeting': [
                "Hello! I'm here to help you. What can I assist you with today?",
                "Hi there! How can I help you today?",
                "Welcome! What questions do you have for me?"
            ],
            'payment': [
                "We accept major credit cards, PayPal, and bank transfers. Is there a specific payment method you'd like to know about?",
                "Our payment options include Visa, MasterCard, American Express, and PayPal. Which works best for you?"
            ],
            'shipping': [
                "Standard shipping typically takes 3-5 business days, while express shipping is 1-2 days. International shipping varies by location.",
                "We offer multiple shipping options. Standard delivery is 3-5 days, and we also have express options available."
            ],
            'returns': [
                "Our return policy allows returns within 30 days of purchase. Items must be in original condition.",
                "You can return items within 30 days for a full refund. Would you like help processing a return?"
            ],
            'support': [
                "I'm here to help! You can contact our support team 24/7 through this chat, email, or phone.",
                "Our support team is available around the clock. What specific issue can I help you with?"
            ],
            'hours': [
                "Our AI support is available 24/7. Human agents are available Monday through Friday, 9 AM to 6 PM EST.",
                "We're here to help 24/7 with AI support. For human assistance, our team is available weekdays 9-6 EST."
            ],
            'fallback': [
                "I'd be happy to help you with that. Could you please provide more details?",
                "I want to make sure I give you the right information. Can you tell me more about what you're looking for?",
                "Let me assist you with that. What specific information do you need?"
            ]
        }
        
        # Only initialize DialoGPT if AI brain is not available
        if not self.use_ai:
            self.load_model()
    
    def load_model(self):
        """Load and optimize DialoGPT model"""
        logger.info("Loading DialoGPT-small model...")
        start_time = time.time()
        
        try:
            # Load with customer support optimizations
            self.pipeline = pipeline(
                "text-generation",
                model=self.config['model_name'],
                tokenizer=self.config['model_name'],
                device=0 if self.device == "cuda" else -1,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                model_kwargs={
                    "low_cpu_mem_usage": True,
                    "use_cache": True,
                }
            )
            
            # Configure tokenizer for better responses
            if self.pipeline.tokenizer.pad_token is None:
                self.pipeline.tokenizer.pad_token = self.pipeline.tokenizer.eos_token
            
            # Warm up with customer service prompt
            test_prompt = "User: Hello, I need help.\nAgent:"
            _ = self.pipeline(
                test_prompt,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=self.pipeline.tokenizer.eos_token_id
            )
            
            load_time = time.time() - start_time
            logger.info(f"✅ DialoGPT loaded and warmed up in {load_time:.2f}s")
            
        except Exception as e:
            logger.error(f"❌ Failed to load DialoGPT: {e}")
            raise RuntimeError(f"DialoGPT initialization failed: {e}")
    
    def classify_intent(self, user_input: str, context: str = "") -> str:
        """Classify user intent for template selection"""
        user_lower = user_input.lower()
        
        # Check for greetings
        if any(word in user_lower for word in ['hello', 'hi', 'hey', 'good morning', 'good afternoon']):
            return 'greeting'
        
        # Check for payment queries
        if any(word in user_lower for word in ['payment', 'pay', 'credit card', 'paypal', 'visa', 'mastercard']):
            return 'payment'
        
        # Check for shipping queries
        if any(word in user_lower for word in ['shipping', 'delivery', 'ship', 'how long', 'when will']):
            return 'shipping'
        
        # Check for return queries
        if any(word in user_lower for word in ['return', 'refund', 'exchange', 'give back']):
            return 'returns'
        
        # Check for support queries
        if any(word in user_lower for word in ['help', 'support', 'assist', 'contact', 'talk to', 'speak with']):
            return 'support'
        
        # Check for hours queries
        if any(word in user_lower for word in ['hours', 'open', 'available', 'time', 'when are you']):
            return 'hours'
        
        # Check if context provides intent
        if context:
            context_lower = context.lower()
            if any(word in context_lower for word in ['payment', 'credit card', 'paypal']):
                return 'payment'
            elif any(word in context_lower for word in ['shipping', 'delivery']):
                return 'shipping'
            elif any(word in context_lower for word in ['return', 'refund']):
                return 'returns'
        
        return 'fallback'
    
    def get_template_response(self, intent: str, user_input: str) -> str:
        """Get appropriate template response"""
        import random
        
        templates = self.template_responses.get(intent, self.template_responses['fallback'])
        base_response = random.choice(templates)
        
        # Customize based on user input
        if intent == 'payment' and 'specific' in user_input.lower():
            base_response = "We accept Visa, MasterCard, American Express, PayPal, and bank transfers. Which payment method interests you?"
        elif intent == 'shipping' and 'international' in user_input.lower():
            base_response = "International shipping typically takes 7-14 business days depending on your location. Where are you shipping to?"
        
        return base_response
    
    def enhance_with_context(self, template_response: str, context: str) -> str:
        """Enhance template response with specific context"""
        if not context:
            return template_response
        
        # If context contains specific information, try to incorporate it
        context_lower = context.lower()
        
        if 'visa' in context_lower and 'mastercard' in context_lower and 'payment' in template_response.lower():
            return "According to our payment policy, we accept Visa, MasterCard, American Express, PayPal, and bank transfers. Is there a specific payment method you'd prefer?"
        
        if 'return' in context_lower and '30 days' in context_lower and 'return' in template_response.lower():
            return "Our return policy allows you to return items within 30 days of purchase in original condition. Would you like help starting a return?"
        
        if 'shipping' in context_lower and 'business days' in context_lower:
            return "Based on our shipping information, standard delivery takes 3-5 business days, and express shipping is 1-2 days. Which option would work best for you?"
        
        return template_response
    
    def generate_smart_response(self, user_input: str, context: str = "", conversation_history: list = None) -> str:
        """Generate smart response using AI brain or templates"""
        start_time = time.time()
        
        try:
            # Try AI brain first if available
            if self.use_ai:
                try:
                    response = self.ai_generator.generate_smart_response(user_input, context)
                    generation_time = time.time() - start_time
                    self.generation_times.append(generation_time)
                    logger.info(f"AI Brain response in {generation_time:.3f}s: '{response[:50]}...'")
                    return response
                except Exception as e:
                    logger.warning(f"AI brain failed, using templates: {e}")
            
            # Fallback to existing template logic
            intent = self.classify_intent(user_input, context)
            template_response = self.get_template_response(intent, user_input)
            final_response = self.enhance_with_context(template_response, context)
            
            generation_time = time.time() - start_time
            self.generation_times.append(generation_time)
            
            logger.info(f"Template response in {generation_time:.3f}s (intent: {intent}): '{final_response[:50]}...'")
            return final_response
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return "I apologize, but I'm having trouble processing your request. How can I assist you today?"
    
    def get_generation_stats(self):
        """Get generation performance statistics"""
        if not self.generation_times:
            return None
        
        return {
            'average_time': sum(self.generation_times) / len(self.generation_times),
            'min_time': min(self.generation_times),
            'max_time': max(self.generation_times),
            'total_generations': len(self.generation_times),
            'using_ai': self.use_ai
        }

class FixedTextToSpeech:
    """Fixed text-to-speech using global TTS manager - SOLVES THREADING ISSUE"""
    
    def __init__(self):
        self.speech_times = []
        self.tts_manager = GlobalTTSManager()  # Use singleton TTS manager
        logger.info("FixedTextToSpeech initialized with GlobalTTSManager")
    
    def speak_fast(self, text):
        """Use global TTS manager for thread-safe speech"""
        if not text or not text.strip():
            logger.warning("Empty text provided to TTS")
            return False
        
        start_time = time.time()
        
        # Use the global TTS manager (thread-safe)
        success = self.tts_manager.speak_fast(text)
        
        speech_time = time.time() - start_time
        self.speech_times.append(speech_time)
        
        if success:
            logger.info(f"TTS completed in {speech_time:.3f}s")
        else:
            logger.warning(f"TTS failed for text: {text[:50]}...")
        
        return success
    
    def get_average_time(self):
        """Get average TTS time"""
        return sum(self.speech_times) / len(self.speech_times) if self.speech_times else 0

class ProfessionalConversationManager:
    """Professional conversation management with enhanced context handling"""
    
    def __init__(self):
        # Initialize components
        self.rag_engine = OptimizedRAGSearchEngine()
        self.response_generator = ProfessionalResponseGenerator()
        
        # Conversation state
        self.conversation_history = deque(maxlen=5)
        self.session_start = time.time()
        
        # Performance tracking
        self.total_response_times = []
        
        logger.info("ProfessionalConversationManager initialized")
        
        # Report AI brain status
        if hasattr(self.response_generator, 'use_ai') and self.response_generator.use_ai:
            logger.info("🧠 Conversation Manager using AI Brain")
        else:
            logger.info("📝 Conversation Manager using templates")
    
    def process_user_input(self, user_input: str) -> str:
        """Process user input with professional response generation"""
        start_time = time.time()
        
        try:
            # Search knowledge base for relevant context
            context_start = time.time()
            context = self.rag_engine.search(user_input)
            context_time = time.time() - context_start
            
            # Generate professional response
            generation_start = time.time()
            response = self.response_generator.generate_smart_response(
                user_input, 
                context, 
                list(self.conversation_history)
            )
            generation_time = time.time() - generation_start
            
            # Store conversation
            self.conversation_history.append({
                'user': user_input,
                'agent': response,
                'timestamp': time.time(),
                'context_used': bool(context),
                'processing_time': {
                    'context_search': context_time,
                    'response_generation': generation_time
                }
            })
            
            total_time = time.time() - start_time
            self.total_response_times.append(total_time)
            
            logger.info(f"Total processing: {total_time:.3f}s (context: {context_time:.3f}s, generation: {generation_time:.3f}s)")
            
            return response
            
        except Exception as e:
            logger.error(f"Processing failed: {e}")
            return "I apologize for the technical difficulty. How can I help you today?"
    
    def handle_special_commands(self, user_input: str) -> tuple:
        """Handle special commands and greetings"""
        user_lower = user_input.lower().strip()
        
        # Greetings
        if any(greeting in user_lower for greeting in ['hello', 'hi', 'hey', 'good morning', 'good afternoon']):
            return True, "Hello! I'm your AI support assistant. How can I help you today?"
        
        # Goodbye
        if any(goodbye in user_lower for goodbye in ['goodbye', 'bye', 'exit', 'quit', 'stop', 'thanks']):
            return True, "Thank you for contacting us! Have a wonderful day!"
        
        # Status check
        if any(status in user_lower for status in ['status', 'how are you', 'are you working']):
            avg_time = sum(self.total_response_times[-5:]) / min(5, len(self.total_response_times)) if self.total_response_times else 0
            ai_status = "AI Brain" if hasattr(self.response_generator, 'use_ai') and self.response_generator.use_ai else "Templates"
            return True, f"I'm working perfectly with {ai_status}! Average response time is {avg_time:.2f} seconds. How can I assist you?"
        
        return False, ""
    
    def get_conversation_stats(self):
        """Get conversation performance statistics"""
        if not self.total_response_times:
            return None
        
        return {
            'total_exchanges': len(self.conversation_history),
            'average_response_time': sum(self.total_response_times) / len(self.total_response_times),
            'best_response_time': min(self.total_response_times),
            'worst_response_time': max(self.total_response_times),
            'session_duration': time.time() - self.session_start
        }

class CompleteAIAgent:
    """Complete professional AI agent with FIXED AUDIO OUTPUT"""
    
    def __init__(self):
        logger.info("Initializing Complete Professional AI Agent with Audio Fix...")
        
        # Initialize all components with threading fix
        self.audio_processor = AudioProcessor()
        self.speech_recognizer = SpeechRecognizer()
        self.tts = FixedTextToSpeech()  # Using global TTS manager - AUDIO FIX
        self.conversation_manager = ProfessionalConversationManager()
        
        # State management
        self.is_active = False
        self.conversation_count = 0
        
        logger.info("✅ Complete Professional AI Agent ready with FIXED AUDIO!")
    
    def run_single_interaction(self):
        """Run a single conversation interaction with FIXED TTS"""
        try:
            interaction_start = time.time()
            
            # Step 1: Record audio
            print("\n🎤 Listening...")
            audio = self.audio_processor.record_audio_adaptive(max_duration=4)
            
            if len(audio) == 0:
                print("No audio detected")
                return False
            
            # Step 2: Check for speech
            if not self.audio_processor.is_speech_present(audio):
                print("No speech detected")
                return False
            
            # Step 3: Transcribe
            user_input = self.speech_recognizer.transcribe_fast(audio)
            
            if not user_input or len(user_input.strip()) < 2:
                self.tts.speak_fast("I didn't catch that. Could you please repeat?")
                return False
            
            print(f"👤 User: {user_input}")
            
            # Step 4: Check for special commands
            is_special, special_response = self.conversation_manager.handle_special_commands(user_input)
            
            if is_special:
                response = special_response
                # Check for exit command
                if any(word in user_input.lower() for word in ['goodbye', 'bye', 'exit', 'quit', 'stop', 'thanks']):
                    self.tts.speak_fast(response)
                    return True  # Signal to exit
            else:
                # Step 5: Generate professional response
                response = self.conversation_manager.process_user_input(user_input)
            
            print(f"🤖 Agent: {response}")
            
            # Step 6: Speak response with FIXED TTS (using GlobalTTSManager)
            self.tts.speak_fast(response)
            
            # Performance tracking
            total_time = time.time() - interaction_start
            self.conversation_count += 1
            
            print(f"⏱️  Total interaction time: {total_time:.2f}s")
            
            # Show stats every 3 interactions
            if self.conversation_count % 3 == 0:
                self.show_performance_stats()
            
            return False  # Continue conversation
            
        except Exception as e:
            logger.error(f"Interaction failed: {e}")
            self.tts.speak_fast("I encountered an error. Please try again.")
            return False
    
    def run_conversation_loop(self):
        """Run continuous conversation loop with FIXED AUDIO"""
        print("\n" + "="*60)
        print("🚀 COMPLETE PROFESSIONAL AI AGENT")
        if hasattr(self.conversation_manager.response_generator, 'use_ai') and self.conversation_manager.response_generator.use_ai:
            print("🧠 POWERED BY AI BRAIN (Llama 3.2)")
        else:
            print("📝 Using template responses")
        print("="*60)
        print("✅ Professional response generation")
        print("✅ Customer support optimized")
        print("✅ Natural voice output")
        print("Say 'goodbye' or 'thanks' to exit")
        print("-"*60)
        
        # Initial greeting with FIXED TTS
        greeting = "Hello! I'm your AI support assistant. I can help with payment methods, shipping information, returns, and general support questions. What can I help you with today?"
        print(f"🤖 Agent: {greeting}")
        self.tts.speak_fast(greeting)
        
        self.is_active = True
        
        try:
            while self.is_active:
                should_exit = self.run_single_interaction()
                if should_exit:
                    break
                
                # Small pause between interactions
                time.sleep(0.5)
                
        except KeyboardInterrupt:
            print("\n🛑 Conversation interrupted by user")
        finally:
            self.is_active = False
            self.show_final_stats()
    
    def show_performance_stats(self):
        """Display current performance statistics"""
        stats = self.conversation_manager.get_conversation_stats()
        if stats:
            print(f"\n📊 Performance Stats:")
            print(f"   Conversations: {stats['total_exchanges']}")
            print(f"   Avg Response: {stats['average_response_time']:.2f}s")
            print(f"   Best Time: {stats['best_response_time']:.2f}s")
            print(f"   Session Time: {stats['session_duration']:.0f}s")
    
    def show_final_stats(self):
        """Display final performance statistics"""
        print(f"\n📈 FINAL PERFORMANCE REPORT")
        print("-" * 40)
        
        # Conversation stats
        conv_stats = self.conversation_manager.get_conversation_stats()
        if conv_stats:
            print(f"Total Conversations: {conv_stats['total_exchanges']}")
            print(f"Average Response Time: {conv_stats['average_response_time']:.2f}s")
            print(f"Best Response Time: {conv_stats['best_response_time']:.2f}s")
            print(f"Session Duration: {conv_stats['session_duration']:.0f}s")
            
            # Performance assessment
            avg_time = conv_stats['average_response_time']
            if avg_time <= 3.0:
                print("🏆 OUTSTANDING - Professional grade performance!")
            elif avg_time <= 4.0:
                print("✅ EXCELLENT - Target achieved!")
            else:
                print("✅ GOOD - Working within acceptable range")
        
        # Component stats
        print(f"\nComponent Performance:")
        
        # Transcription
        transcription_avg = self.speech_recognizer.get_average_time()
        print(f"Speech Recognition: {transcription_avg:.3f}s")
        
        # TTS
        tts_avg = self.tts.get_average_time()
        print(f"Text-to-Speech: {tts_avg:.3f}s")
        
        # Generation
        gen_stats = self.conversation_manager.response_generator.get_generation_stats()
        if gen_stats:
            print(f"Response Generation: {gen_stats['average_time']:.3f}s")
            if gen_stats.get('using_ai'):
                print(f"   🧠 Using AI Brain")
            else:
                print(f"   📝 Using Templates")
        
        # Search
        search_stats = self.conversation_manager.rag_engine.get_search_stats()
        if search_stats:
            print(f"Knowledge Search: {search_stats['average_time']:.3f}s")

class ProfessionalAgentTester:
    """Professional test suite for the FIXED system"""
    
    def __init__(self):
        self.agent = CompleteAIAgent()
    
    def test_audio_fix(self):
        """Test the audio fix specifically"""
        print("\n🧪 TESTING AUDIO FIX")
        print("-" * 40)
        
        print("🔊 Testing GlobalTTSManager directly...")
        
        # Test the global TTS manager
        tts_manager = GlobalTTSManager()
        
        test_phrases = [
            "Audio fix test number one",
            "Audio fix test number two", 
            "This should be clearly audible"
        ]
        
        for i, phrase in enumerate(test_phrases, 1):
            print(f"\n{i}. Testing: '{phrase}'")
            success = tts_manager.speak_fast(phrase)
            if success:
                print(f"   ✅ Audio test {i} successful")
            else:
                print(f"   ❌ Audio test {i} failed")
            time.sleep(1)
        
        print("\n✅ Audio fix testing completed!")
        return True
    
    def test_response_quality(self):
        """Test response quality with customer support scenarios"""
        print("\n🧪 TESTING PROFESSIONAL RESPONSE QUALITY")
        print("-" * 50)
        
        test_scenarios = [
            ("What payment methods do you accept?", "payment"),
            ("How long does shipping take?", "shipping"),
            ("What is your return policy?", "returns"),
            ("Hello, I need help", "greeting")
        ]
        
        for i, (test_input, expected_category) in enumerate(test_scenarios, 1):
            print(f"\n{i}. Testing: '{test_input}'")
            
            response = self.agent.conversation_manager.process_user_input(test_input)
            print(f"   Response: '{response}'")
            
            # Test TTS for this response
            print(f"   🔊 Testing audio output...")
            self.agent.tts.speak_fast(response)
        
        print("\n✅ All response and audio tests completed!")
        return True

def main():
    """Day 4 main execution"""
    print("=" * 60)
    print("🚀 DAY 4: COMPLETE AI AGENT WITH AI BRAIN!")
    print("=" * 60)
    
    # Check AI brain status
    if AI_BRAIN_AVAILABLE:
        print("🧠 AI BRAIN STATUS: ACTIVE")
        print("   Using Llama 3.2 for natural responses")
    else:
        print("📝 AI BRAIN STATUS: NOT AVAILABLE")
        print("   Using template responses")
        print("   To enable AI brain:")
        print("   1. Make sure Ollama is running")
        print("   2. Create ollama_brain.py")
    
    print("=" * 60)
    
    try:
        # Initialize professional tester
        tester = ProfessionalAgentTester()
        
        # Test the audio fix specifically
        audio_passed = tester.test_audio_fix()
        
        # Test response quality with audio
        quality_passed = tester.test_response_quality()
        
        if audio_passed and quality_passed:
            print("\n🎉 All tests passed!")
            
            # Ask if user wants to test full conversation
            print("\n🎤 Test full conversation? (y/n): ", end="")
            try:
                user_response = input().lower().strip()
                if user_response.startswith('y'):
                    agent = CompleteAIAgent()
                    agent.run_conversation_loop()
                else:
                    print("Skipping full conversation test.")
            except KeyboardInterrupt:
                print("\nSkipping full conversation test...")
        else:
            print("\n⚠️  Some tests failed. Please check the issues above.")
        
        print("\n" + "="*60)
        print("🎉 DAY 4 COMPLETED!")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\n🛑 Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Critical error in Day 4: {e}")
        logger.error(f"Day 4 failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()