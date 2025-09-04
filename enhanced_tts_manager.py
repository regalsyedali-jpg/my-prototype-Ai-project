# enhanced_tts_manager.py - Natural voice using Edge-TTS

import edge_tts
import asyncio
import pygame
import tempfile
import os
import threading
import time
import logging
import sounddevice as sd
import numpy as np
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize pygame mixer for audio playback
pygame.mixer.init()

class EnhancedHybridTTS:
    """Enhanced TTS with natural Microsoft voices"""
    
    def __init__(self):
        self.energy_threshold = 0.000003
        self.is_speaking = False
        self.should_stop = False
        
        # Available natural voices (you can choose)
        self.voices = {
            'female_us': 'en-US-AriaNeural',      # Natural female US voice
            'male_us': 'en-US-GuyNeural',         # Natural male US voice
            'female_uk': 'en-GB-SoniaNeural',     # British female
            'male_uk': 'en-GB-RyanNeural',        # British male
            'female_friendly': 'en-US-JennyNeural', # Friendly female voice
        }
        
        # Select your preferred voice here
        self.selected_voice = self.voices['female_friendly']
        
        # Performance tracking
        self.method_usage = {"edge": 0, "pyttsx3": 0, "sentence": 0, "file": 0}
        
        logger.info(f"✅ Enhanced TTS initialized with voice: {self.selected_voice}")
    
    def monitor_microphone(self):
        """Monitor for interruptions while speaking"""
        time.sleep(0.2)
        
        with sd.InputStream(samplerate=16000, channels=1, blocksize=256) as stream:
            while self.is_speaking and not self.should_stop:
                try:
                    audio, _ = stream.read(256)
                    energy = np.mean(audio ** 2)
                    
                    if energy > self.energy_threshold:
                        logger.info(f"🎯 Interrupt detected! Energy: {energy:.6f}")
                        self.should_stop = True
                        pygame.mixer.music.stop()  # Stop playback immediately
                        break
                        
                except Exception as e:
                    logger.debug(f"Monitor error: {e}")
                    
                time.sleep(0.01)
    
    async def generate_speech(self, text, output_file):
        """Generate speech using Edge-TTS"""
        communicate = edge_tts.Communicate(text, self.selected_voice)
        await communicate.save(output_file)
    
    def speak_with_edge_tts(self, text):
        """Speak using natural Edge-TTS voice"""
        logger.info("Using Edge-TTS (natural voice)")
        self.method_usage["edge"] += 1
        
        # Create temporary file for audio
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
        temp_path = temp_file.name
        temp_file.close()
        
        try:
            # Generate speech
            print("🎵 Generating natural speech...")
            asyncio.run(self.generate_speech(text, temp_path))
            
            self.is_speaking = True
            self.should_stop = False
            
            # Start monitoring for interrupts
            monitor_thread = threading.Thread(target=self.monitor_microphone, daemon=True)
            monitor_thread.start()
            
            # Play the audio using pygame
            pygame.mixer.music.load(temp_path)
            pygame.mixer.music.play()
            
            # Wait for playback to finish or interrupt
            while pygame.mixer.music.get_busy() and not self.should_stop:
                time.sleep(0.1)
            
            if self.should_stop:
                pygame.mixer.music.stop()
                logger.info("✅ Speech interrupted")
                
            self.is_speaking = False
            
            # Clean up temp file
            try:
                os.unlink(temp_path)
            except:
                pass
            
            return self.should_stop
            
        except Exception as e:
            logger.error(f"Edge-TTS error: {e}")
            # Fallback to pyttsx3
            return self.speak_with_pyttsx3_fallback(text)
    
    def speak_with_pyttsx3_fallback(self, text):
        """Fallback to pyttsx3 if Edge-TTS fails"""
        logger.info("Using pyttsx3 fallback")
        self.method_usage["pyttsx3"] += 1
        
        import pyttsx3
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        self.is_speaking = True
        self.should_stop = False
        
        # Start monitoring
        monitor_thread = threading.Thread(target=self.monitor_microphone, daemon=True)
        monitor_thread.start()
        
        for i, sentence in enumerate(sentences):
            if self.should_stop:
                logger.info(f"Interrupted at sentence {i+1}/{len(sentences)}")
                return True
            
            engine = pyttsx3.init()
            
            # Try to use better voice
            voices = engine.getProperty('voices')
            for voice in voices:
                if 'zira' in voice.name.lower() or 'hazel' in voice.name.lower():
                    engine.setProperty('voice', voice.id)
                    break
            
            engine.setProperty('rate', 170)
            engine.setProperty('volume', 0.9)
            
            engine.say(sentence)
            engine.runAndWait()
            
            engine.stop()
            del engine
            
            if self.should_stop:
                return True
        
        self.is_speaking = False
        return False
    
    def speak_smart(self, text, user_input_duration=0, force_method=None):
        """
        Intelligently choose speaking method
        Now prioritizes Edge-TTS for natural voice
        """
        print(f"🗣️  Agent: {text}")
        
        # Clean text for TTS
        text = re.sub(r'[^\w\s.,!?-]', '', text)
        text = text.strip()
        
        if not text:
            return False
        
        # For short responses or when network might be slow, use pyttsx3
        word_count = len(text.split())
        
        # Use Edge-TTS for better quality (unless very short)
        if word_count > 5:  # Use natural voice for anything substantial
            return self.speak_with_edge_tts(text)
        else:  # Very short responses - use fast pyttsx3
            return self.speak_with_pyttsx3_fallback(text)
    
    def list_available_voices(self):
        """List all available Edge-TTS voices"""
        async def get_voices():
            voices = await edge_tts.list_voices()
            english_voices = [v for v in voices if v["Locale"].startswith("en-")]
            return english_voices
        
        voices = asyncio.run(get_voices())
        print("\n📢 Available English voices:")
        for v in voices[:10]:  # Show first 10
            print(f"  - {v['ShortName']}: {v['Gender']}, {v['Locale']}")
        return voices