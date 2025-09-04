# tts_manager.py - Centralized TTS management to avoid circular imports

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

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HybridInterruptibleTTS:
    """Smart hybrid TTS that chooses method based on context"""
    
    def __init__(self):
        self.energy_threshold = 0.000003  # Your calibrated threshold
        self.is_speaking = False
        self.should_stop = False
        
        # Performance tracking
        self.method_usage = {"sentence": 0, "file": 0}
        
        logger.info("✅ Hybrid Interruptible TTS initialized")
    
    def monitor_microphone(self):
        """Monitor for interruptions while speaking"""
        time.sleep(0.2)  # Small delay for TTS to start
        
        with sd.InputStream(samplerate=16000, channels=1, blocksize=256) as stream:
            while self.is_speaking and not self.should_stop:
                try:
                    audio, _ = stream.read(256)
                    energy = np.mean(audio ** 2)
                    
                    if energy > self.energy_threshold:
                        logger.info(f"🎯 Interrupt detected! Energy: {energy:.6f}")
                        self.should_stop = True
                        break
                        
                except Exception as e:
                    logger.debug(f"Monitor error: {e}")
                    
                time.sleep(0.01)
    
    def speak_sentence_by_sentence(self, text):
        """Fast method for short responses"""
        logger.info("Using SENTENCE method (fast)")
        self.method_usage["sentence"] += 1
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        self.is_speaking = True
        self.should_stop = False
        
        # Start monitoring
        monitor_thread = threading.Thread(target=self.monitor_microphone, daemon=True)
        monitor_thread.start()
        
        # Speak each sentence
        for i, sentence in enumerate(sentences):
            if self.should_stop:
                logger.info(f"Interrupted at sentence {i+1}/{len(sentences)}")
                return True
            
            # Create new engine for each sentence
            engine = pyttsx3.init()
            engine.setProperty('rate', 170)
            engine.setProperty('volume', 0.8)
            
            engine.say(sentence)
            engine.runAndWait()
            
            engine.stop()
            del engine
            
            if self.should_stop:
                return True
        
        self.is_speaking = False
        return False
    
    def speak_with_file_playback(self, text):
        """Smooth method for long responses"""
        logger.info("Using FILE PLAYBACK method (smooth)")
        self.method_usage["file"] += 1
        
        # Generate speech to file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        temp_path = temp_file.name
        temp_file.close()
        
        # Save speech to file
        engine = pyttsx3.init()
        engine.setProperty('rate', 170)
        engine.save_to_file(text, temp_path)
        engine.runAndWait()
        engine.stop()
        del engine
        
        self.is_speaking = True
        self.should_stop = False
        
        # Start monitoring
        monitor_thread = threading.Thread(target=self.monitor_microphone, daemon=True)
        monitor_thread.start()
        
        # Play audio file
        try:
            wf = wave.open(temp_path, 'rb')
            p = pyaudio.PyAudio()
            
            stream = p.open(
                format=p.get_format_from_width(wf.getsampwidth()),
                channels=wf.getnchannels(),
                rate=wf.getframerate(),
                output=True
            )
            
            chunk_size = 1024
            data = wf.readframes(chunk_size)
            
            while data and not self.should_stop:
                stream.write(data)
                data = wf.readframes(chunk_size)
            
            stream.stop_stream()
            stream.close()
            p.terminate()
            wf.close()
            
            os.unlink(temp_path)
            
            self.is_speaking = False
            
            return self.should_stop
                
        except Exception as e:
            logger.error(f"Playback error: {e}")
            self.is_speaking = False
            return False
    
    def speak_smart(self, text, user_input_duration=0, force_method=None):
        """
        Intelligently choose speaking method based on context
        
        Args:
            text: The text to speak
            user_input_duration: How long the user spoke (in seconds)
            force_method: Override automatic selection ("sentence" or "file")
        """
        print(f"🗣️  Agent: {text}")
        
        # Allow manual override
        if force_method == "sentence":
            return self.speak_sentence_by_sentence(text)
        elif force_method == "file":
            return self.speak_with_file_playback(text)
        
        # Smart selection based on input duration and response length
        word_count = len(text.split())
        
        # Decision logic
        if user_input_duration < 4.0 and word_count < 30:
            # Short question + short answer = Fast method
            logger.info(f"Quick exchange detected (input: {user_input_duration:.1f}s, {word_count} words)")
            return self.speak_sentence_by_sentence(text)
        
        elif user_input_duration >= 4.0 or word_count > 50:
            # Long question OR long answer = Smooth method
            logger.info(f"Detailed exchange detected (input: {user_input_duration:.1f}s, {word_count} words)")
            return self.speak_with_file_playback(text)
        
        else:
            # Medium length = Sentence method (prioritize speed)
            logger.info(f"Medium exchange detected (input: {user_input_duration:.1f}s, {word_count} words)")
            return self.speak_sentence_by_sentence(text)
        # At the end of tts_manager.py, add:

# Import the enhanced version if available
try:
    from enhanced_tts_manager import EnhancedHybridTTS
    
    # Replace the standard HybridInterruptibleTTS with enhanced version
    class HybridInterruptibleTTS(EnhancedHybridTTS):
        """Override with enhanced natural voice version"""
        pass
    
    print("🎵 Natural voice enhancement loaded successfully!")
    
except ImportError:
    # If enhanced version not available, use original
    print("⚠️ Using standard voice (enhanced version not found)")
    pass