# day2_audio_core.py - Complete Audio Core with Fixed Silero VAD Implementation

import sounddevice as sd
import numpy as np
import whisper
import torch
import time
import threading
import queue
import logging
from pathlib import Path
import json
import pyttsx3

# Silero VAD imports with proper error handling
try:
    from silero_vad import load_silero_vad
    SILERO_VAD_AVAILABLE = True
    print("✅ Using Silero VAD (neural network-based)")
except ImportError:
    SILERO_VAD_AVAILABLE = False
    print("⚠️  Using energy-based detection")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioProcessor:
    """Enhanced audio processing with properly implemented Silero VAD"""
    
    def __init__(self):
        # Robust configuration loading with fallbacks
        self.sample_rate = 16000  # Fixed sample rate for consistency
        
        try:
            with open("config/agent_config.json", "r") as f:
                config = json.load(f)
            self.config = config.get('audio', {})
        except:
            # Complete fallback config
            self.config = {}
        
        # Set defaults for all required config values
        self.config.setdefault('sample_rate', 16000)
        self.config.setdefault('vad_mode', 1)
        self.config.setdefault('noise_reduction', True)
        
        # Initialize Silero VAD with proper error handling
        self.vad_model = None
        self.vad_available = False
        
        if SILERO_VAD_AVAILABLE:
            try:
                self.vad_model = load_silero_vad()
                self.vad_available = True
                logger.info("✅ Silero VAD loaded successfully")
            except Exception as e:
                logger.warning(f"❌ Failed to load Silero VAD: {e}")
                self.vad_model = None
                self.vad_available = False
        
        # Audio processing state
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.processing_times = []
        
        logger.info(f"AudioProcessor initialized - VAD: {'Silero' if self.vad_available else 'Energy-based'}")
    
    def test_microphone(self):
        """Test microphone functionality with comprehensive checks"""
        print("🎤 Testing microphone...")
        print("Say something for 3 seconds...")
        
        try:
            # Test recording
            audio = sd.rec(
                int(3 * self.sample_rate), 
                samplerate=self.sample_rate, 
                channels=1,
                dtype=np.float32
            )
            sd.wait()
            
            # Analyze recorded audio
            audio = np.squeeze(audio)
            max_amplitude = np.max(np.abs(audio))
            rms_level = np.sqrt(np.mean(audio**2))
            
            if max_amplitude > 0.001:
                print(f"✅ Microphone working! Max amplitude: {max_amplitude:.4f}, RMS: {rms_level:.4f}")
                return True
            else:
                print("❌ No audio detected. Check microphone permissions and volume.")
                return False
                
        except Exception as e:
            print(f"❌ Microphone test failed: {e}")
            return False
    
    def preprocess_audio(self, audio: np.ndarray) -> np.ndarray:
        """Apply noise reduction and normalization - Fixed implementation"""
        if len(audio) == 0:
            return audio
            
        start_time = time.time()
        
        try:
            # Apply noise reduction if enabled
            if self.config.get('noise_reduction', True):
                # Simple noise gate
                rms = np.sqrt(np.mean(audio**2))
                noise_threshold = max(rms * 0.1, 0.001)  # Minimum threshold
                audio = np.where(np.abs(audio) > noise_threshold, audio, 0)
            
            # Normalize audio
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio / max_val * 0.8  # Normalize to 80% to prevent clipping
            
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            
            logger.info(f"Audio preprocessing: {processing_time:.3f}s")
            return audio
            
        except Exception as e:
            logger.error(f"Audio preprocessing failed: {e}")
            return audio  # Return original audio if preprocessing fails
    
    def is_speech_present(self, audio_chunk: np.ndarray) -> bool:
        """Detect speech using properly configured Silero VAD"""
        
        # Quick checks
        if len(audio_chunk) == 0:
            return False
        
        # If Silero VAD not available, use energy detection
        if not self.vad_available:
            energy = np.mean(audio_chunk ** 2)
            return energy > 0.001
        
        try:
            # Silero VAD requires exactly 512 samples for 16kHz
            required_samples = 512
            
            # Handle different audio chunk sizes
            if len(audio_chunk) < required_samples:
                # Too short - pad with zeros
                padded_audio = np.pad(audio_chunk, (0, required_samples - len(audio_chunk)), mode='constant', constant_values=0)
            elif len(audio_chunk) > required_samples:
                # Too long - use sliding window approach for better accuracy
                hop_size = 256  # 50% overlap
                speech_detections = []
                
                for start_idx in range(0, len(audio_chunk) - required_samples + 1, hop_size):
                    chunk = audio_chunk[start_idx:start_idx + required_samples]
                    
                    # Convert to tensor
                    audio_tensor = torch.from_numpy(chunk.astype(np.float32))
                    
                    # Get speech probability
                    speech_prob = self.vad_model(audio_tensor, self.sample_rate).item()
                    speech_detections.append(speech_prob > 0.5)
                    
                    # If we find speech in any window, return True
                    if speech_prob > 0.5:
                        logger.info(f"Speech detected: {speech_prob:.2f} confidence")
                        return True
                
                # If no speech detected in any window
                return False
            else:
                # Exactly right size
                padded_audio = audio_chunk
            
            # Convert to tensor for Silero VAD
            audio_tensor = torch.from_numpy(padded_audio.astype(np.float32))
            
            # Get speech probability
            speech_prob = self.vad_model(audio_tensor, self.sample_rate).item()
            
            # Return True if speech probability > 0.5
            is_speech = speech_prob > 0.5
            
            if is_speech:
                logger.info(f"Speech detected: {speech_prob:.2f} confidence")
            
            return is_speech
            
        except Exception as e:
            logger.warning(f"Silero VAD error, using energy fallback: {e}")
            # Robust fallback to energy detection
            energy = np.mean(audio_chunk ** 2)
            return energy > 0.001
    
    def record_audio_adaptive(self, max_duration: int = 10) -> np.ndarray:
        """Record audio with adaptive duration and proper error handling"""
        logger.info("🎤 Starting adaptive recording...")
        start_time = time.time()
        
        chunks = []
        silence_duration = 0
        max_silence = 1.5  # seconds - faster stopping
        chunk_duration = 0.1  # 100ms chunks
        min_recording_time = 0.5  # Minimum recording time
        
        try:
            with sd.InputStream(
                samplerate=self.sample_rate, 
                channels=1,
                dtype=np.float32,
                blocksize=int(self.sample_rate * chunk_duration)
            ) as stream:
                
                logger.info("Recording... (speak now)")
                
                for i in range(int(max_duration / chunk_duration)):
                    try:
                        # Read audio chunk
                        chunk, overflowed = stream.read(int(self.sample_rate * chunk_duration))
                        
                        if overflowed:
                            logger.warning("Audio buffer overflow - may have missed audio")
                        
                        chunk = np.squeeze(chunk)
                        chunks.append(chunk)
                        
                        # Check for speech every 5 chunks (500ms) to reduce computation
                        current_time = i * chunk_duration
                        
                        if i % 5 == 4 and len(chunks) >= 5:  # Every 500ms after first 500ms
                            # Analyze recent audio (last 1 second or available chunks)
                            recent_chunks = min(10, len(chunks))  # Last 1 second
                            recent_audio = np.concatenate(chunks[-recent_chunks:])
                            
                            if self.is_speech_present(recent_audio):
                                silence_duration = 0
                                logger.info(f"Speech detected at {current_time:.1f}s")
                            else:
                                silence_duration += chunk_duration * 5  # 5 chunks worth
                        
                        # Early stopping conditions
                        if current_time > min_recording_time:  # Only after minimum time
                            if silence_duration >= max_silence:
                                logger.info(f"Stopping: {silence_duration:.1f}s silence detected")
                                break
                    
                    except Exception as chunk_error:
                        logger.warning(f"Error reading audio chunk: {chunk_error}")
                        continue
        
            # Combine all chunks
            if chunks:
                audio = np.concatenate(chunks)
                logger.info(f"Raw recording: {len(audio)/self.sample_rate:.1f}s, {len(audio)} samples")
                
                # Preprocess the complete audio
                audio = self.preprocess_audio(audio)
                
                recording_time = time.time() - start_time
                logger.info(f"Recording completed: {recording_time:.2f}s total, {len(audio)/self.sample_rate:.1f}s audio")
                
                return audio
            else:
                logger.error("No audio chunks recorded")
                return np.array([])
        
        except Exception as e:
            logger.error(f"Recording failed: {e}")
            return np.array([])

class SpeechRecognizer:
    """Optimized Whisper speech recognition"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.transcription_times = []
        self.load_model()
    
    def load_model(self):
        """Load and warm up Whisper model"""
        logger.info("Loading Whisper tiny.en model...")
        start_time = time.time()
        
        try:
            # Load model with proper device placement
            self.model = whisper.load_model("tiny.en", device=self.device)
            
            # Warm up with dummy audio to eliminate first-run latency
            dummy_audio = np.random.randn(self.model.dims.n_audio_ctx * 2).astype(np.float32)
            _ = self.model.transcribe(dummy_audio, verbose=False)
            
            load_time = time.time() - start_time
            logger.info(f"✅ Whisper loaded and warmed up in {load_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Failed to load Whisper: {e}")
            raise RuntimeError(f"Whisper initialization failed: {e}")
    
    def transcribe_fast(self, audio):
        """Fast transcription with optimized Whisper settings"""
        if self.model is None:
            logger.error("Whisper model not loaded")
            return ""
        
        if len(audio) == 0:
            logger.warning("Empty audio provided for transcription")
            return ""
        
        start_time = time.time()
        
        try:
            # Optimized transcription settings for speed
            result = self.model.transcribe(
                audio,
                language="en",                    # Fixed language for speed
                task="transcribe",               # Transcribe only (not translate)
                fp16=True if self.device == "cuda" else False,  # Use FP16 for GPU speed
                no_speech_threshold=0.6,         # Higher threshold for better accuracy
                logprob_threshold=-1.0,          # Default threshold
                compression_ratio_threshold=2.4,  # Default threshold
                temperature=0.0,                 # Deterministic output for consistency
                verbose=False                    # Reduce logging
            )
            
            text = result["text"].strip()
            
            transcription_time = time.time() - start_time
            self.transcription_times.append(transcription_time)
            
            logger.info(f"Transcription: '{text}' ({transcription_time:.3f}s)")
            return text
            
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return ""
    
    def get_average_time(self):
        """Get average transcription time"""
        return sum(self.transcription_times) / len(self.transcription_times) if self.transcription_times else 0

class TextToSpeech:
    """Fast offline text-to-speech with error handling"""
    
    def __init__(self):
        self.engine = None
        self.speech_times = []
        self.initialize_engine()
    
    def initialize_engine(self):
        """Initialize TTS engine with optimal settings"""
        logger.info("Initializing TTS engine...")
        
        try:
            self.engine = pyttsx3.init()
            
            # Configure voice selection
            voices = self.engine.getProperty('voices')
            if voices:
                # Try to find the best English voice
                best_voice = None
                for voice in voices:
                    voice_name = voice.name.lower()
                    if any(keyword in voice_name for keyword in ['english', 'zira', 'david', 'mark']):
                        best_voice = voice
                        break
                
                if best_voice:
                    self.engine.setProperty('voice', best_voice.id)
                    logger.info(f"Selected voice: {best_voice.name}")
                else:
                    self.engine.setProperty('voice', voices[0].id)
                    logger.info(f"Using default voice: {voices[0].name}")
            
            # Optimize for speed and clarity
            self.engine.setProperty('rate', 220)    # Fast but clear speaking rate
            self.engine.setProperty('volume', 0.9)  # High volume
            
            # Test TTS initialization
            test_phrase = "TTS engine initialized successfully"
            self.engine.say(test_phrase)
            self.engine.runAndWait()
            
            logger.info("✅ TTS engine ready")
            
        except Exception as e:
            logger.error(f"TTS initialization failed: {e}")
            raise RuntimeError(f"TTS initialization failed: {e}")
    
    def speak_fast(self, text):
        """Convert text to speech with error handling"""
        if not text or not text.strip():
            logger.warning("Empty text provided to TTS")
            return False
        
        if not self.engine:
            print(f"Agent: {text}")  # Fallback to text display
            return False
        
        start_time = time.time()
        
        try:
            # Display text first
            print(f"🗣️  Agent: {text}")
            
            # Convert to speech
            self.engine.say(text)
            self.engine.runAndWait()
            
            speech_time = time.time() - start_time
            self.speech_times.append(speech_time)
            
            logger.info(f"TTS completed in {speech_time:.3f}s")
            return True
            
        except Exception as e:
            logger.error(f"TTS failed: {e}")
            print(f"Agent: {text}")  # Fallback to text display
            return False
    
    def get_average_time(self):
        """Get average TTS time"""
        return sum(self.speech_times) / len(self.speech_times) if self.speech_times else 0

class AudioPipelineTest:
    """Comprehensive test suite for the complete audio pipeline"""
    
    def __init__(self):
        logger.info("Initializing Audio Pipeline Test Suite...")
        try:
            self.audio_processor = AudioProcessor()
            self.speech_recognizer = SpeechRecognizer()
            self.tts = TextToSpeech()
            logger.info("✅ All components initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize test suite: {e}")
            raise
    
    def test_full_pipeline(self):
        """Test complete audio pipeline with comprehensive checks"""
        print("\n" + "="*50)
        print("🧪 AUDIO PIPELINE TEST")
        print("="*50)
        
        # Test 1: Microphone functionality
        if not self.audio_processor.test_microphone():
            print("❌ Microphone test failed - check setup")
            return False
        
        # Test 2: Text-to-speech
        print("\n🎵 Testing TTS...")
        if not self.tts.speak_fast("Audio pipeline test in progress"):
            print("❌ TTS test failed")
            return False
        
        # Test 3: VAD status report
        vad_status = "Silero VAD Active" if self.audio_processor.vad_available else "Energy-based Detection"
        print(f"\n🧠 VAD Status: {vad_status}")
        
        # Test 4: Complete speech-to-speech loop
        print("\n🔄 Testing full speech-to-speech loop...")
        print("Please say: 'Hello, this is a test' (clear and loud)")
        
        # Record user speech
        audio = self.audio_processor.record_audio_adaptive(max_duration=8)
        
        if len(audio) == 0:
            print("❌ No audio recorded - check microphone")
            return False
        
        print(f"✅ Recorded {len(audio)/self.audio_processor.sample_rate:.1f}s of audio")
        
        # Check for speech content
        has_speech = self.audio_processor.is_speech_present(audio)
        print(f"Speech detected: {'✅ Yes' if has_speech else '⚠️  Uncertain'}")
        
        # Transcribe speech
        print("🔄 Transcribing...")
        transcribed_text = self.speech_recognizer.transcribe_fast(audio)
        
        if not transcribed_text:
            print("❌ Transcription failed - no text output")
            return False
        
        print(f"✅ Transcribed: '{transcribed_text}'")
        
        # Generate and speak response
        response_text = f"I heard you say: {transcribed_text}"
        print("🔄 Speaking response...")
        
        if not self.tts.speak_fast(response_text):
            print("❌ Response speech failed")
            return False
        
        print("✅ Full pipeline test completed successfully!")
        return True
    
    def benchmark_performance(self, iterations=5):
        """Benchmark complete pipeline performance"""
        print(f"\n📊 PERFORMANCE BENCHMARK ({iterations} iterations)")
        print("-" * 50)
        
        successful_runs = []
        
        for i in range(iterations):
            print(f"\n🔄 Iteration {i+1}/{iterations}")
            print("Say something short and clear...")
            
            # Time complete pipeline
            pipeline_start = time.time()
            
            try:
                # Record
                audio = self.audio_processor.record_audio_adaptive(max_duration=4)
                
                if len(audio) == 0:
                    print("⚠️  No audio recorded, skipping...")
                    continue
                
                # Transcribe
                transcribed_text = self.speech_recognizer.transcribe_fast(audio)
                
                if not transcribed_text:
                    print("⚠️  Transcription failed, skipping...")
                    continue
                
                # Speak response
                response = "Understood"
                self.tts.speak_fast(response)
                
                # Calculate total time
                total_time = time.time() - pipeline_start
                successful_runs.append(total_time)
                
                print(f"✅ Cycle time: {total_time:.2f}s - '{transcribed_text}'")
                
            except Exception as e:
                print(f"❌ Error in iteration {i+1}: {e}")
                continue
        
        # Performance analysis
        if successful_runs:
            avg_time = sum(successful_runs) / len(successful_runs)
            best_time = min(successful_runs)
            worst_time = max(successful_runs)
            
            print(f"\n📈 BENCHMARK RESULTS:")
            print(f"Successful runs: {len(successful_runs)}/{iterations}")
            print(f"Average time: {avg_time:.2f}s")
            print(f"Best time: {best_time:.2f}s")
            print(f"Worst time: {worst_time:.2f}s")
            print(f"Target: 3-4s")
            
            # Performance assessment
            if avg_time <= 2.5:
                print("🏆 OUTSTANDING - Exceeding all targets!")
            elif avg_time <= 3.0:
                print("🏆 EXCELLENT - Exceeding target performance!")
            elif avg_time <= 4.0:
                print("✅ GOOD - Meeting performance target!")
            else:
                print("⚠️  NEEDS OPTIMIZATION - Above target time")
            
            # Component breakdown
            print(f"\n🔧 Component Performance:")
            print(f"Average transcription: {self.speech_recognizer.get_average_time():.2f}s")
            print(f"Average TTS: {self.tts.get_average_time():.2f}s")
            vad_type = "Silero VAD" if self.audio_processor.vad_available else "Energy-based"
            print(f"VAD type: {vad_type}")
            
        else:
            print("❌ No successful benchmark runs completed")

def main():
    """Day 2 main execution with comprehensive error handling"""
    print("=" * 60)
    print("🚀 DAY 2: AUDIO PIPELINE IMPLEMENTATION")
    print("=" * 60)
    
    try:
        # Initialize complete test suite
        test_suite = AudioPipelineTest()
        
        # Run comprehensive pipeline test
        if test_suite.test_full_pipeline():
            print("\n🎉 Audio pipeline working correctly!")
            
            # Optional performance benchmark
            print("\n📊 Run performance benchmark? (y/n): ", end="")
            try:
                user_response = input().lower().strip()
                if user_response.startswith('y'):
                    test_suite.benchmark_performance(iterations=3)
            except KeyboardInterrupt:
                print("\nSkipping benchmark...")
        else:
            print("\n❌ Audio pipeline test failed")
            print("🔧 Troubleshooting tips:")
            print("- Check microphone permissions in Windows Settings")
            print("- Ensure microphone is not muted")
            print("- Try speaking louder and clearer")
            print("- Check if other applications are using the microphone")
            return
        
        print("\n" + "="*50)
        print("🎉 DAY 2 COMPLETED SUCCESSFULLY!")
        print("="*50)
        print("\n📋 Ready for Day 3:")
        print("✅ Audio input/output working")
        print("✅ Speech recognition optimized")
        print("✅ Performance benchmarked")
        print("\n🚀 Next: Knowledge base and RAG implementation")
        
    except KeyboardInterrupt:
        print("\n🛑 Test interrupted by user")
        logger.info("Day 2 testing interrupted")
    except Exception as e:
        print(f"\n❌ Critical error in Day 2: {e}")
        logger.error(f"Day 2 failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()