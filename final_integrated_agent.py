# final_integrated_agent.py - Complete AI Customer Support Agent with Smart Hybrid TTS

import pyttsx3
import threading
import sounddevice as sd
import numpy as np
import time
import logging
import tempfile
import os
import wave
import pyaudio
import re
from collections import deque

# Import your existing components
from day2_audio_core import AudioProcessor, SpeechRecognizer
from day3_knowledge_rag import OptimizedRAGSearchEngine
from day4_llm_generation import ProfessionalResponseGenerator, ProfessionalConversationManager
from tts_manager import HybridInterruptibleTTS

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SmartCustomerSupportAgent:
    """Complete AI Customer Support Agent with smart hybrid TTS"""
    
    def __init__(self):
        logger.info("🚀 Initializing Smart Customer Support Agent...")
        
        # Initialize components
        self.audio_processor = AudioProcessor()
        self.speech_recognizer = SpeechRecognizer()
        self.tts = HybridInterruptibleTTS()
        self.rag_engine = OptimizedRAGSearchEngine()
        self.response_generator = ProfessionalResponseGenerator()
        self.conversation_manager = ProfessionalConversationManager()
        
        # Conversation state
        self.conversation_history = deque(maxlen=10)
        self.is_active = False
        
        # Performance tracking
        self.interaction_times = []
        self.audio_durations = []
        
        logger.info("✅ Smart Customer Support Agent ready!")
    
    def run_single_interaction(self):
        """Run one interaction with smart TTS selection"""
        try:
            interaction_start = time.time()
            
            # Step 1: Record audio (track duration)
            print("\n🎤 Listening...")
            audio_start = time.time()
            audio = self.audio_processor.record_audio_adaptive(max_duration=10)
            audio_duration = time.time() - audio_start
            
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
                # Use fast method for error messages
                self.tts.speak_smart("I didn't catch that. Could you please repeat?", 
                                   user_input_duration=1.0)
                return False
            
            print(f"👤 User: {user_input}")
            logger.info(f"User spoke for {audio_duration:.1f} seconds")
            
            # Step 4: Check for exit commands
            if any(word in user_input.lower() for word in ['goodbye', 'bye', 'exit', 'quit', 'thanks']):
                self.tts.speak_smart("Thank you for contacting us! Have a wonderful day!", 
                                   user_input_duration=audio_duration)
                return True  # Signal to exit
            
            # Step 5: Generate response
            response = self.conversation_manager.process_user_input(user_input)
            
            # Step 6: Speak with SMART method selection based on input duration
            was_interrupted = self.tts.speak_smart(
                response, 
                user_input_duration=audio_duration
            )
            
            # Step 7: Handle interruption
            if was_interrupted:
                print("🎤 You interrupted! Listening...")
                
                # Quick acknowledgment
                engine = pyttsx3.init()
                engine.setProperty('rate', 200)
                engine.say("Yes?")
                engine.runAndWait()
                engine.stop()
                del engine
                
                # Listen for follow-up
                time.sleep(0.3)
                follow_up_audio = self.audio_processor.record_audio_adaptive(max_duration=8)
                
                if len(follow_up_audio) > 0 and self.audio_processor.is_speech_present(follow_up_audio):
                    follow_up = self.speech_recognizer.transcribe_fast(follow_up_audio)
                    if follow_up:
                        print(f"👤 User (interrupt): {follow_up}")
                        # Process the interruption as new input
                        interrupt_response = self.conversation_manager.process_user_input(follow_up)
                        # Use appropriate method for interrupt response
                        self.tts.speak_smart(interrupt_response, user_input_duration=2.0)
            
            # Performance tracking
            total_time = time.time() - interaction_start
            self.interaction_times.append(total_time)
            self.audio_durations.append(audio_duration)
            
            print(f"⏱️  Interaction time: {total_time:.2f}s | Method: {self.get_last_method_used()}")
            
            return False  # Continue conversation
            
        except Exception as e:
            logger.error(f"Interaction failed: {e}")
            self.tts.speak_smart("I encountered an error. Please try again.", 
                               user_input_duration=1.0)
            return False
    
    def get_last_method_used(self):
        """Get which TTS method was used last"""
        if self.tts.method_usage["file"] > 0 and self.tts.method_usage["sentence"] > 0:
            # Check which was used most recently
            return "File" if self.tts.method_usage["file"] > self.tts.method_usage["sentence"] else "Sentence"
        elif self.tts.method_usage["file"] > 0:
            return "File"
        else:
            return "Sentence"
    
    def run_conversation_loop(self):
        """Main conversation loop"""
        print("\n" + "="*70)
        print("🤖 SMART AI CUSTOMER SUPPORT AGENT")
        print("="*70)
        print("✨ Features:")
        print("   • Natural interruption at any time")
        print("   • Smart TTS selection (fast vs smooth)")
        print("   • Professional customer service responses")
        print("   • Say 'goodbye' to end")
        print("-"*70)
        
        # Greeting
        greeting = "Hello! I'm your AI customer support assistant. How can I help you today?"
        self.tts.speak_smart(greeting, user_input_duration=0)
        
        self.is_active = True
        
        try:
            while self.is_active:
                should_exit = self.run_single_interaction()
                if should_exit:
                    break
                time.sleep(0.3)
                
        except KeyboardInterrupt:
            print("\n🛑 Conversation ended by user")
        finally:
            self.show_performance_stats()
    
    def show_performance_stats(self):
        """Display performance statistics"""
        if self.interaction_times:
            print("\n" + "="*70)
            print("📊 PERFORMANCE STATISTICS")
            print("-"*70)
            print(f"Total interactions: {len(self.interaction_times)}")
            print(f"Average response time: {sum(self.interaction_times)/len(self.interaction_times):.2f}s")
            print(f"Best response time: {min(self.interaction_times):.2f}s")
            print(f"TTS Methods used:")
            print(f"   • Sentence (fast): {self.tts.method_usage['sentence']} times")
            print(f"   • File (smooth): {self.tts.method_usage['file']} times")
            
            if self.audio_durations:
                avg_input = sum(self.audio_durations) / len(self.audio_durations)
                print(f"Average user input duration: {avg_input:.1f}s")
            
            print("="*70)


def main():
    """Main entry point"""
    print("="*70)
    print("🚀 FINAL INTEGRATED AI CUSTOMER SUPPORT AGENT")
    print("="*70)
    
    agent = SmartCustomerSupportAgent()
    
    # Menu
    print("\nSelect mode:")
    print("1. Start conversation")
    print("2. Test TTS methods")
    print("3. Exit")
    
    choice = input("Enter choice (1-3): ").strip()
    
    if choice == "1":
        agent.run_conversation_loop()
    
    elif choice == "2":
        # Test both methods
        test_text = "This is a test of our hybrid text to speech system. It can choose between fast and smooth methods."
        
        print("\nTesting FAST method (sentence):")
        agent.tts.speak_smart(test_text, user_input_duration=2.0)  # Force fast
        
        print("\nTesting SMOOTH method (file):")
        agent.tts.speak_smart(test_text, user_input_duration=5.0)  # Force smooth
        
        print("\n✅ Test complete!")
    
    else:
        print("Goodbye!")


if __name__ == "__main__":
    main()