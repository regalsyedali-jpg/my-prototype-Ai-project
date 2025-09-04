# working_interrupt_tts.py - The ACTUAL working solution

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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WorkingInterruptibleTTS:
    """Actually working interruptible TTS"""
    
    def __init__(self):
        self.is_speaking = False
        self.should_stop = False
        self.energy_threshold = 0.000003  # Your headphone setup level
        
        print("✅ Working Interruptible TTS initialized")
        print(f"   Threshold: {self.energy_threshold:.6f}")
    
    def monitor_microphone(self):
        """Monitor for interrupts while speaking"""
        # Small delay to let TTS start
        time.sleep(0.2)
        print("🟢 Listening for interrupts...")
        
        with sd.InputStream(samplerate=16000, channels=1, blocksize=256) as stream:
            while self.is_speaking and not self.should_stop:
                try:
                    audio, _ = stream.read(256)
                    energy = np.mean(audio ** 2)
                    
                    if energy > self.energy_threshold:
                        print(f"\n🎯 Interrupt detected! Energy: {energy:.6f}")
                        self.should_stop = True
                        break
                        
                except:
                    pass
                    
                time.sleep(0.01)
    
    def speak_sentence_by_sentence(self, text):
        """Speak sentence by sentence (ACTUALLY WORKS)"""
        print(f"\n🗣️  Speaking: {text[:50]}...")
        
        # Split into sentences
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        self.is_speaking = True
        self.should_stop = False
        
        # Start monitoring
        monitor_thread = threading.Thread(target=self.monitor_microphone, daemon=True)
        monitor_thread.start()
        
        # Speak each sentence
        for i, sentence in enumerate(sentences):
            if self.should_stop:
                print(f"\n✅ Interrupted at sentence {i+1}/{len(sentences)}")
                return True
            
            print(f"   Speaking sentence {i+1}: {sentence[:30]}...")
            
            # Create new engine for each sentence
            engine = pyttsx3.init()
            engine.setProperty('rate', 170)
            engine.setProperty('volume', 0.8)
            
            # Speak the FULL sentence at once
            engine.say(sentence)
            engine.runAndWait()
            
            engine.stop()
            del engine
            
            # Check for interrupt between sentences
            if self.should_stop:
                print(f"\n✅ Interrupted after sentence {i+1}")
                return True
        
        self.is_speaking = False
        print("\n✅ Completed all sentences")
        return False
    
    def speak_with_file_playback(self, text):
        """Alternative: Save to file first, then play with interruption"""
        print(f"\n🗣️  Preparing speech: {text[:50]}...")
        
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
        
        print("📢 Playing speech (interrupt anytime)...")
        
        # Play the file with interruption capability
        self.is_speaking = True
        self.should_stop = False
        
        # Start monitoring
        monitor_thread = threading.Thread(target=self.monitor_microphone, daemon=True)
        monitor_thread.start()
        
        # Play audio file
        try:
            # Open wave file
            wf = wave.open(temp_path, 'rb')
            
            # Initialize PyAudio
            p = pyaudio.PyAudio()
            
            # Open stream
            stream = p.open(
                format=p.get_format_from_width(wf.getsampwidth()),
                channels=wf.getnchannels(),
                rate=wf.getframerate(),
                output=True
            )
            
            # Play chunks
            chunk_size = 1024
            data = wf.readframes(chunk_size)
            
            while data and not self.should_stop:
                stream.write(data)
                data = wf.readframes(chunk_size)
            
            # Cleanup
            stream.stop_stream()
            stream.close()
            p.terminate()
            wf.close()
            
            # Delete temp file
            os.unlink(temp_path)
            
            self.is_speaking = False
            
            if self.should_stop:
                print("\n✅ Playback interrupted!")
                return True
            else:
                print("\n✅ Playback completed")
                return False
                
        except Exception as e:
            print(f"Playback error: {e}")
            self.is_speaking = False
            return False


class SimplestWorkingSolution:
    """The simplest solution that actually works"""
    
    def __init__(self):
        self.stop_flag = threading.Event()
        self.energy_threshold = 0.000003
    
    def speak_with_simple_interrupt(self, text):
        """Simplest working approach"""
        print(f"\n🗣️  Speaking: {text}")
        print("🎤 Say anything to interrupt...")
        
        # Reset flag
        self.stop_flag.clear()
        
        # Start monitor thread
        def monitor():
            with sd.InputStream(samplerate=16000, channels=1, blocksize=512) as stream:
                while not self.stop_flag.is_set():
                    try:
                        audio, _ = stream.read(512)
                        energy = np.mean(audio ** 2)
                        if energy > self.energy_threshold:
                            print(f"\n🛑 Interrupt! Energy: {energy:.6f}")
                            self.stop_flag.set()
                            break
                    except:
                        pass
        
        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()
        
        # Split text into small chunks (10-15 words)
        words = text.split()
        chunk_size = 10
        chunks = [' '.join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
        
        print(f"Speaking {len(chunks)} chunks...")
        
        for i, chunk in enumerate(chunks):
            if self.stop_flag.is_set():
                print(f"✅ Interrupted at chunk {i+1}/{len(chunks)}")
                return True
            
            # Speak chunk
            engine = pyttsx3.init()
            engine.setProperty('rate', 170)
            engine.say(chunk)
            engine.runAndWait()
            engine.stop()
            del engine
            
            # Brief check for interrupt
            time.sleep(0.05)
        
        print("✅ Completed")
        return False


# TEST THE SOLUTIONS
print("="*60)
print("🧪 TESTING WORKING SOLUTIONS")
print("="*60)
print("\nChoose method:")
print("1. Sentence-by-sentence (recommended)")
print("2. File playback method") 
print("3. Simple chunk method")
print("-"*60)

choice = input("Enter choice (1-3): ").strip()

test_text = ("Hello, this is a test of the interruption system. "
             "You should be able to hear this complete sentence. "
             "Try interrupting me at any point during this speech. "
             "The system will stop when you start speaking.")

if choice == "1":
    tts = WorkingInterruptibleTTS()
    print("\n📢 You will hear COMPLETE SENTENCES")
    print("Interrupt by speaking normally")
    input("Press Enter to start...")
    was_interrupted = tts.speak_sentence_by_sentence(test_text)
    
elif choice == "2":
    tts = WorkingInterruptibleTTS()
    print("\n📢 Speech will be saved then played")
    print("Interrupt by speaking normally")
    input("Press Enter to start...")
    was_interrupted = tts.speak_with_file_playback(test_text)
    
elif choice == "3":
    tts = SimplestWorkingSolution()
    print("\n📢 Speech in 10-word chunks")
    print("Interrupt by speaking normally")
    input("Press Enter to start...")
    was_interrupted = tts.speak_with_simple_interrupt(test_text)
    
else:
    print("Invalid choice")
    was_interrupted = False

if was_interrupted:
    # Quick acknowledgment
    engine = pyttsx3.init()
    engine.setProperty('rate', 200)
    engine.say("Yes, I'm listening")
    engine.runAndWait()
    engine.stop()
    del engine

print("\n" + "="*60)
print("TEST COMPLETE")
print("="*60)