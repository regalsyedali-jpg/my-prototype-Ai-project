# voice_web_app.py - Voice Call Web Interface for North Star AI

from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import threading
import time
import logging
import json
from datetime import datetime
import queue

# Import your existing voice agent
from final_integrated_agent import SmartCustomerSupportAgent
from day2_audio_core import AudioProcessor, SpeechRecognizer
from tts_manager import HybridInterruptibleTTS

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'north-star-ai-voice-2024'
CORS(app)

class VoiceCallManager:
    """Manages voice call sessions"""
    
    def __init__(self):
        self.agent = None
        self.call_active = False
        self.call_thread = None
        self.call_start_time = None
        self.interaction_count = 0
        self.conversation_log = []
        
    def start_call(self):
        """Start a new voice call session"""
        if self.call_active:
            return {'success': False, 'message': 'Call already in progress'}
        
        try:
            # Initialize the agent
            self.agent = SmartCustomerSupportAgent()
            self.call_active = True
            self.call_start_time = datetime.now()
            self.interaction_count = 0
            self.conversation_log = []
            
            # Start the conversation in a separate thread
            self.call_thread = threading.Thread(target=self._run_conversation)
            self.call_thread.daemon = True
            self.call_thread.start()
            
            return {
                'success': True, 
                'message': 'Call started',
                'start_time': self.call_start_time.isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to start call: {e}")
            self.call_active = False
            return {'success': False, 'message': str(e)}
    
    def _run_conversation(self):
        """Run the actual voice conversation"""
        try:
            # Initial greeting
            greeting = "Hello! Welcome to North Star AI customer support. How can I help you today?"
            self.agent.tts.speak_smart(greeting, user_input_duration=0)
            self._log_interaction("Agent", greeting)
            
            # Run conversation loop
            while self.call_active:
                # Run single interaction
                should_exit = self.agent.run_single_interaction()
                self.interaction_count += 1
                
                if should_exit:
                    self.end_call()
                    break
                
                time.sleep(0.3)
                
        except Exception as e:
            logger.error(f"Conversation error: {e}")
            self.call_active = False
    
    def _log_interaction(self, speaker, text):
        """Log conversation interactions"""
        self.conversation_log.append({
            'speaker': speaker,
            'text': text,
            'timestamp': datetime.now().isoformat()
        })
    
    def end_call(self):
        """End the current call"""
        if not self.call_active:
            return {'success': False, 'message': 'No active call'}
        
        self.call_active = False
        
        # Calculate call duration
        duration = 0
        if self.call_start_time:
            duration = (datetime.now() - self.call_start_time).total_seconds()
        
        # Get performance stats if available
        stats = {}
        if self.agent and hasattr(self.agent, 'interaction_times'):
            if self.agent.interaction_times:
                stats = {
                    'total_interactions': len(self.agent.interaction_times),
                    'avg_response_time': sum(self.agent.interaction_times) / len(self.agent.interaction_times),
                    'call_duration_seconds': duration
                }
        
        return {
            'success': True,
            'message': 'Call ended',
            'duration': duration,
            'interactions': self.interaction_count,
            'stats': stats
        }
    
    def get_status(self):
        """Get current call status"""
        return {
            'call_active': self.call_active,
            'interactions': self.interaction_count,
            'duration': (datetime.now() - self.call_start_time).total_seconds() if self.call_start_time and self.call_active else 0
        }

# Initialize the call manager
call_manager = VoiceCallManager()

@app.route('/')
def home():
    """Serve the voice call interface"""
    return render_template('voice_call.html')

@app.route('/api/start_call', methods=['POST'])
def start_call():
    """Start a new voice call"""
    result = call_manager.start_call()
    return jsonify(result)

@app.route('/api/end_call', methods=['POST'])
def end_call():
    """End the current call"""
    result = call_manager.end_call()
    return jsonify(result)

@app.route('/api/call_status', methods=['GET'])
def call_status():
    """Get current call status"""
    status = call_manager.get_status()
    return jsonify(status)

if __name__ == '__main__':
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║                    NORTH STAR AI                        ║
    ║               Voice Customer Support                     ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    
    🎤 Voice Interface Ready
    🌐 Open your browser: http://localhost:5000
    🛑 Press Ctrl+C to stop
    """)
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=False)
    except KeyboardInterrupt:
        print("\n👋 North Star AI shutting down...")