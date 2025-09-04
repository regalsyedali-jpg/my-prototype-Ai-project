# ollama_brain_http.py - Fast HTTP API Integration for Ollama

import requests
import time
import logging
import json
from typing import Optional, Dict, List
from collections import deque

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OllamaBrainHTTP:
    """Fast AI Brain using Ollama HTTP API"""
    
    def __init__(self, model_name="llama3.2:3b"):
        self.model_name = model_name
        self.api_url = "http://localhost:11434/api/generate"
        self.conversation_history = deque(maxlen=3)  # Reduced from 5 to 3 for speed
        
        # Optimized system prompt (shorter = faster)
        self.system_prompt = """You are a helpful customer support agent for North Star AI.
Be professional and friendly. Keep responses under 2 sentences.

Company Info:
- Payment: Visa, MasterCard, PayPal, bank transfers
- Shipping: Standard 3-5 days, Express 1-2 days
- Returns: 30 days, original condition
- Hours: AI 24/7

Respond conversationally, as if speaking."""
        
        # Create a session for connection pooling
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
        
        # Test connection
        self.test_connection()
        logger.info(f"✅ OllamaBrainHTTP initialized with {model_name}")
    
    def test_connection(self):
        """Verify Ollama API is accessible"""
        try:
            response = self.session.post(
                self.api_url,
                json={
                    "model": self.model_name,
                    "prompt": "Hi",
                    "stream": False,
                    "options": {"num_predict": 1}
                },
                timeout=5
            )
            if response.status_code == 200:
                logger.info("✅ Ollama API connection successful")
                return True
        except Exception as e:
            logger.error(f"❌ Cannot connect to Ollama API: {e}")
            logger.error("Make sure Ollama is running (ollama serve)")
            return False
    
    def generate_response(self, user_input: str, context: str = "", use_history: bool = True) -> Dict:
        """Generate fast AI response using HTTP API"""
        start_time = time.time()
        
        try:
            # Build optimized prompt (shorter = faster)
            prompt_parts = [self.system_prompt]
            
            # Add minimal context if available
            if context:
                # Limit context to 100 characters for speed
                context = context[:100]
                prompt_parts.append(f"\nContext: {context}")
            
            # Add only last exchange for speed
            if use_history and self.conversation_history:
                last_exchange = self.conversation_history[-1]
                prompt_parts.append(f"\nPrevious: User asked about {last_exchange['user'][:30]}")
            
            # Add current input
            prompt_parts.append(f"\nUser: {user_input}\nAssistant:")
            
            full_prompt = "\n".join(prompt_parts)
            
            # Make API call with optimized settings
            response = self.session.post(
                self.api_url,
                json={
                    "model": self.model_name,
                    "prompt": full_prompt,
                    "stream": False,  # We'll implement streaming in next phase
                    "options": {
                        "num_predict": 50,  # Limit tokens for speed
                        "temperature": 0.7,
                        "top_k": 40,
                        "top_p": 0.9,
                        "num_ctx": 512,  # Smaller context window
                    }
                },
                timeout=5  # 5 second timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result.get('response', '').strip()
                
                # Clean up response
                response_text = response_text.replace("Assistant:", "").strip()
                
                # Store in minimal history
                self.conversation_history.append({
                    'user': user_input[:50],  # Store only first 50 chars
                    'response': response_text[:100],
                    'timestamp': time.time()
                })
                
                generation_time = time.time() - start_time
                
                logger.info(f"HTTP API response in {generation_time:.2f}s")
                
                return {
                    'success': True,
                    'response': response_text,
                    'time': generation_time,
                    'method': 'ollama_http'
                }
            else:
                raise Exception(f"API error: {response.status_code}")
                
        except requests.Timeout:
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
    
    def generate_streaming(self, user_input: str, context: str = "") -> Dict:
        """Generate response with streaming (for future implementation)"""
        # This will be Phase 2 - streaming responses
        # For now, using regular generation
        return self.generate_response(user_input, context)
    
    def reset_conversation(self):
        """Clear conversation history"""
        self.conversation_history.clear()
        logger.info("Conversation history reset")
    
    def get_stats(self):
        """Get brain statistics"""
        return {
            'model': self.model_name,
            'history_size': len(self.conversation_history),
            'api_url': self.api_url,
            'method': 'HTTP API'
        }


# Enhanced response generator using HTTP API
class EnhancedResponseGeneratorHTTP:
    """Fast response generator using HTTP API"""
    
    def __init__(self, use_ai_brain=True):
        self.use_ai_brain = use_ai_brain
        self.ai_brain = None
        
        if use_ai_brain:
            try:
                self.ai_brain = OllamaBrainHTTP()
                logger.info("✅ AI Brain (HTTP) activated")
            except Exception as e:
                logger.warning(f"AI Brain unavailable: {e}, using templates")
                self.use_ai_brain = False
        
        # Fallback templates
        self.template_responses = {
            'greeting': "Hello! I'm here to help you. What can I assist you with today?",
            'payment': "We accept Visa, MasterCard, American Express, PayPal, and bank transfers.",
            'shipping': "Standard shipping takes 3-5 business days. Express is 1-2 days.",
            'returns': "You can return items within 30 days in original condition.",
            'fallback': "I'd be happy to help you with that. Could you provide more details?"
        }
    
    def generate_smart_response(self, user_input: str, context: str = "") -> str:
        """Generate response using fast HTTP API with template fallback"""
        
        # Try AI brain first if available
        if self.use_ai_brain and self.ai_brain:
            result = self.ai_brain.generate_response(user_input, context)
            
            if result['success'] and result['time'] < 3.0:  # Only use if fast enough
                logger.info(f"AI response (HTTP) in {result['time']:.2f}s")
                return result['response']
            elif result['time'] >= 3.0:
                logger.warning(f"AI too slow ({result['time']:.2f}s), using template")
            else:
                logger.warning(f"AI failed: {result.get('error', 'unknown')}")
        
        # Fallback to templates
        return self._get_template_response(user_input)
    
    def _get_template_response(self, user_input: str) -> str:
        """Fast template response"""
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


# Test the HTTP implementation
if __name__ == "__main__":
    print("="*60)
    print("TESTING OLLAMA HTTP API INTEGRATION")
    print("="*60)
    
    # Test the HTTP brain
    brain = OllamaBrainHTTP()
    
    test_inputs = [
        "Hello",
        "What payment methods do you accept?",
        "How long does shipping take?",
    ]
    
    total_time = 0
    for user_input in test_inputs:
        print(f"\n👤 User: {user_input}")
        result = brain.generate_response(user_input)
        if result['success']:
            print(f"🤖 AI: {result['response']}")
            print(f"⏱️  Time: {result['time']:.2f}s")
            total_time += result['time']
        else:
            print(f"❌ Error: {result['error']}")
    
    print(f"\n📊 Average response time: {total_time/len(test_inputs):.2f}s")
    print("✅ HTTP API test complete!")

    # Alias for compatibility
EnhancedResponseGenerator = EnhancedResponseGeneratorHTTP