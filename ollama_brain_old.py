# ollama_brain.py - Ollama AI Brain Integration

import subprocess
import time
import logging
import json
from typing import Optional, Dict, List
from collections import deque

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OllamaBrain:
    """AI Brain using Ollama for natural conversation"""
    
    def __init__(self, model_name="llama3.2:3b"):
        self.model_name = model_name
        self.conversation_history = deque(maxlen=5)  # Remember last 5 exchanges
        
        # System prompt for customer support personality
        self.system_prompt = """You are a helpful customer support agent for North Star AI.
Be professional, friendly, and conversational. Keep responses concise but natural.

Company Knowledge:
- Payment: Visa, MasterCard, AmEx, PayPal, bank transfers
- Shipping: Standard (3-5 days), Express (1-2 days), International (7-14 days)  
- Returns: 30 days, original condition required
- Hours: AI 24/7, humans Mon-Fri 9AM-6PM EST

Important: Respond naturally as if speaking, not writing. Be warm and helpful."""
        
        # Check if Ollama is available
        self.check_ollama()
        logger.info(f"✅ OllamaBrain initialized with {model_name}")
    
    def check_ollama(self):
        """Verify Ollama is running"""
        try:
            result = subprocess.run(['ollama', 'list'], capture_output=True, text=True, timeout=2)
            if result.returncode != 0:
                raise Exception("Ollama not running")
            if self.model_name not in result.stdout:
                logger.warning(f"Model {self.model_name} not found, pulling...")
                subprocess.run(['ollama', 'pull', self.model_name], timeout=300)
            return True
        except Exception as e:
            logger.error(f"Ollama check failed: {e}")
            return False
    
    def generate_response(self, user_input: str, context: str = "", use_history: bool = True) -> Dict:
        """Generate natural AI response"""
        start_time = time.time()
        
        try:
            # Build the prompt
            prompt_parts = [self.system_prompt]
            
            # Add context from knowledge base if available
            if context:
                prompt_parts.append(f"\nRelevant Information: {context}")
            
            # Add conversation history if enabled
            if use_history and self.conversation_history:
                prompt_parts.append("\nRecent conversation:")
                for exchange in list(self.conversation_history)[-3:]:  # Last 3 exchanges
                    prompt_parts.append(f"User: {exchange['user']}")
                    prompt_parts.append(f"Assistant: {exchange['response']}")
            
            # Add current user input
            prompt_parts.append(f"\nUser: {user_input}")
            prompt_parts.append("Assistant:")
            
            full_prompt = "\n".join(prompt_parts)
            
            # Call Ollama
            result = subprocess.run(
                ['ollama', 'run', self.model_name, full_prompt],
                capture_output=True,
                text=True,
                timeout=10  # 10 second timeout
            )
            
            if result.returncode == 0:
                response = result.stdout.strip()
                
                # Clean up response
                response = response.replace("Assistant:", "").strip()
                
                # Store in history
                self.conversation_history.append({
                    'user': user_input,
                    'response': response,
                    'timestamp': time.time()
                })
                
                generation_time = time.time() - start_time
                
                return {
                    'success': True,
                    'response': response,
                    'time': generation_time,
                    'method': 'ollama'
                }
            else:
                raise Exception(f"Ollama error: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            logger.warning("Ollama timeout - falling back")
            return {
                'success': False,
                'error': 'timeout',
                'time': time.time() - start_time
            }
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'time': time.time() - start_time
            }
    
    def reset_conversation(self):
        """Clear conversation history"""
        self.conversation_history.clear()
        logger.info("Conversation history reset")
    
    def get_stats(self):
        """Get brain statistics"""
        return {
            'model': self.model_name,
            'history_size': len(self.conversation_history),
            'ready': self.check_ollama()
        }


# Enhanced response generator that uses Ollama
class EnhancedResponseGenerator:
    """Drop-in replacement for ProfessionalResponseGenerator with AI brain"""
    
    def __init__(self, use_ai_brain=True):
        self.use_ai_brain = use_ai_brain
        self.ai_brain = None
        
        if use_ai_brain:
            try:
                self.ai_brain = OllamaBrain()
                logger.info("✅ AI Brain activated")
            except Exception as e:
                logger.warning(f"AI Brain unavailable: {e}, using templates")
                self.use_ai_brain = False
        
        # Fallback templates (your existing ones)
        self.template_responses = {
            'greeting': "Hello! I'm here to help you. What can I assist you with today?",
            'payment': "We accept Visa, MasterCard, American Express, PayPal, and bank transfers.",
            'shipping': "Standard shipping takes 3-5 business days. Express is 1-2 days.",
            'returns': "You can return items within 30 days in original condition.",
            'fallback': "I'd be happy to help you with that. Could you provide more details?"
        }
    
    def generate_smart_response(self, user_input: str, context: str = "") -> str:
        """Generate response using AI brain with template fallback"""
        
        # Try AI brain first if available
        if self.use_ai_brain and self.ai_brain:
            result = self.ai_brain.generate_response(user_input, context)
            
            if result['success']:
                logger.info(f"AI response generated in {result['time']:.2f}s")
                return result['response']
            else:
                logger.warning(f"AI brain failed: {result.get('error', 'unknown')}")
        
        # Fallback to templates
        return self._get_template_response(user_input)
    
    def _get_template_response(self, user_input: str) -> str:
        """Fallback template response"""
        user_lower = user_input.lower()
        
        if any(word in user_lower for word in ['hello', 'hi', 'hey']):
            return self.template_responses['greeting']
        elif 'payment' in user_lower or 'pay' in user_lower:
            return self.template_responses['payment']
        elif 'ship' in user_lower or 'delivery' in user_lower:
            return self.template_responses['shipping']
        elif 'return' in user_lower or 'refund' in user_lower:
            return self.template_responses['returns']
        else:
            return self.template_responses['fallback']


# Test the integration
if __name__ == "__main__":
    print("="*60)
    print("TESTING OLLAMA BRAIN INTEGRATION")
    print("="*60)
    
    # Test the brain
    brain = OllamaBrain()
    
    test_inputs = [
        "Hello, I need help",
        "What payment methods do you accept?",
        "How long does shipping take to New York?",
        "Thanks for your help!"
    ]
    
    for user_input in test_inputs:
        print(f"\n👤 User: {user_input}")
        result = brain.generate_response(user_input)
        if result['success']:
            print(f"🤖 AI: {result['response']}")
            print(f"⏱️  Time: {result['time']:.2f}s")
        else:
            print(f"❌ Error: {result['error']}")
    
    print("\n✅ Integration test complete!")