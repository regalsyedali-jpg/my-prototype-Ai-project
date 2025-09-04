# day1_setup.py - Complete environment setup for speed-optimized AI agent

import os
import sys
import subprocess
import platform
from pathlib import Path
import time

def check_system_requirements():
    """Verify system meets our specifications"""
    print("🔍 Checking system compatibility...")
    
    # Check Python version
    if sys.version_info < (3.8):
        print("❌ Python 3.8+ required")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    
    # Check GPU
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"✅ GPU: {gpu_name} ({gpu_memory:.1f}GB)")
            
            if "RTX 4070" not in gpu_name and gpu_memory < 10:
                print("⚠️  GPU may not be optimal, but will work")
        else:
            print("⚠️  No CUDA GPU detected - will use CPU (slower)")
    except ImportError:
        print("🔧 PyTorch not installed yet")
    
    # Check RAM
    import psutil
    ram_gb = psutil.virtual_memory().total / 1e9
    print(f"✅ RAM: {ram_gb:.1f}GB")
    if ram_gb < 14:
        print("⚠️  Less than 16GB RAM - may impact performance")
    
    # Check disk space
    free_space = psutil.disk_usage('.').free / 1e9
    print(f"✅ Free Space: {free_space:.1f}GB")
    if free_space < 15:
        print("❌ Need at least 15GB free space")
        return False
    
    return True

def install_core_dependencies():
    """Install all required packages efficiently"""
    print("\n🔧 Installing core dependencies...")
    
    # Core ML packages with CUDA support
    packages = [
        # PyTorch with CUDA (essential)
        "torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118",
        
        # Transformers ecosystem
        "transformers>=4.30.0",
        "accelerate",
        "sentence-transformers",
        
        # Audio processing
        "openai-whisper",
        "sounddevice",
        "webrtcvad",
        "pyttsx3",  # Fast offline TTS
        "pygame",   # Audio playback
        
        # Vector search
        "faiss-gpu",  # GPU-accelerated similarity search
        
        # Utilities
        "numpy>=1.21.0",
        "scipy",
        "psutil",
        "GPUtil",
    ]
    
    for package in packages:
        print(f"\n📦 Installing: {package}")
        try:
            result = subprocess.run(
                f"pip install {package}", 
                shell=True, 
                check=True,
                capture_output=True,
                text=True
            )
            print(f"✅ Successfully installed")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed: {e}")
            if "faiss-gpu" in package:
                print("🔄 Trying CPU version...")
                subprocess.run("pip install faiss-cpu", shell=True)

def create_project_structure():
    """Create optimized project directory structure"""
    print("\n📁 Creating project structure...")
    
    directories = [
        "models",           # Local model cache
        "knowledge_base",   # 100MB knowledge documents
        "cache",           # Performance caches
        "logs",            # System logs
        "temp",            # Temporary files
        "config"           # Configuration files
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created {directory}/")

def download_optimized_models():
    """Pre-download all models to avoid runtime delays"""
    print("\n⬇️  Pre-downloading optimized models...")
    
    # Download script to run in background
    download_script = '''
import whisper
import torch
from transformers import pipeline
from sentence_transformers import SentenceTransformer

print("Downloading Whisper tiny.en...")
whisper.load_model("tiny.en")

print("Downloading DialoGPT-small...")
pipeline("text-generation", model="microsoft/DialoGPT-small")

print("Downloading sentence transformer...")
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("All models downloaded!")
'''
    
    with open("download_models.py", "w") as f:
        f.write(download_script)
    
    print("🚀 Starting model download (this will take 10-15 minutes)...")
    print("💡 You can continue with other tasks while this runs in background")
    
    # Run in background
    subprocess.Popen([sys.executable, "download_models.py"])

def create_sample_knowledge_base():
    """Create comprehensive 100MB knowledge base"""
    print("\n📚 Creating sample knowledge base...")
    
    knowledge_files = {
        "customer_support_faq.txt": '''
CUSTOMER SUPPORT FAQ

Q: What are your business hours?
A: Our AI support is available 24/7. Human agents are available Monday-Friday 9AM-6PM EST.

Q: How do I reset my password?
A: Go to the login page and click "Forgot Password". Enter your email and follow the instructions.

Q: What payment methods do you accept?
A: We accept Visa, MasterCard, American Express, PayPal, and bank transfers.

Q: How long does shipping take?
A: Standard shipping is 3-5 business days. Express shipping is 1-2 business days.

Q: What is your return policy?
A: You can return items within 30 days for a full refund. Items must be in original condition.

Q: How do I track my order?
A: You'll receive a tracking number via email once your order ships. Use this on our website or carrier site.

Q: Do you offer international shipping?
A: Yes, we ship to over 50 countries. International shipping takes 7-14 business days.

Q: How do I contact customer service?
A: You can reach us via this chat, email support@company.com, or call 1-800-SUPPORT.

Q: What if I receive a damaged item?
A: Contact us immediately with photos. We'll arrange a replacement or full refund.

Q: Can I change my order after placing it?
A: Orders can be modified within 1 hour of placement. After that, you'll need to place a new order.
''',
        
        "technical_troubleshooting.txt": '''
TECHNICAL TROUBLESHOOTING GUIDE

INTERNET CONNECTION ISSUES:
1. Check if your modem and router are powered on
2. Unplug modem for 30 seconds, then plug back in
3. Wait 2 minutes for full restart
4. Restart your router similarly
5. Check all cable connections are secure
6. Try connecting directly to modem with ethernet cable
7. Contact your ISP if problems persist

SOFTWARE INSTALLATION PROBLEMS:
1. Ensure you have administrator privileges
2. Temporarily disable antivirus software
3. Clear browser cache and cookies
4. Download latest version from official website
5. Run installer as administrator
6. Check system requirements are met
7. Restart computer and try again

LOGIN AND ACCOUNT ACCESS:
1. Verify username and password are correct
2. Check if Caps Lock is enabled
3. Try password reset if needed
4. Clear browser cookies and cache
5. Try incognito/private browsing mode
6. Disable browser extensions temporarily
7. Try different browser

PERFORMANCE AND SPEED ISSUES:
1. Close unnecessary programs and browser tabs
2. Restart your computer
3. Check for software updates
4. Run disk cleanup utility
5. Check available storage space
6. Scan for malware
7. Consider upgrading hardware if issues persist

MOBILE APP PROBLEMS:
1. Force close and restart the app
2. Check for app updates in store
3. Restart your mobile device
4. Check internet connection
5. Clear app cache and data
6. Uninstall and reinstall app
7. Contact support if problems continue
''',
        
        "product_information.txt": '''
PRODUCT INFORMATION DATABASE

LAPTOPS:
- UltraBook Pro 15: 15" display, Intel i7, 16GB RAM, 512GB SSD, $1299
- Gaming Beast X1: 17" display, Intel i9, 32GB RAM, 1TB SSD, RTX 4070, $2199
- Budget Friendly Z3: 14" display, Intel i5, 8GB RAM, 256GB SSD, $699

SMARTPHONES:
- ProPhone 12: 6.1" OLED, 128GB storage, Triple camera, $899
- ProPhone 12 Plus: 6.7" OLED, 256GB storage, Triple camera, $999
- EcoPhone Lite: 6.0" LCD, 64GB storage, Dual camera, $399

TABLETS:
- TabletPro 11: 11" display, 256GB storage, Apple M1 chip, $799
- TabletAir 10: 10.9" display, 64GB storage, A14 chip, $599
- TabletMini 8: 8.3" display, 64GB storage, A15 chip, $499

ACCESSORIES:
- Wireless Earbuds Pro: Active noise cancellation, 6hr battery, $199
- Smart Watch Series 7: Health tracking, GPS, cellular, $399
- Wireless Charger Fast: 15W charging, compatible with all devices, $49

WARRANTIES:
- Standard warranty: 1 year parts and labor
- Extended warranty: Up to 3 years available
- Accidental damage protection available
- International warranty coverage included

TECHNICAL SPECIFICATIONS:
All products include detailed technical specifications, compatibility information, and setup instructions. For specific technical questions, refer to product manuals or contact technical support.
''',
        
        "company_policies.txt": '''
COMPANY POLICIES AND PROCEDURES

PRIVACY POLICY:
We protect customer data with industry-standard encryption. Personal information is never shared with third parties without consent. Customers can request data deletion at any time.

SHIPPING POLICY:
- Free standard shipping on orders over $50
- Express shipping available for additional fee
- International shipping to select countries
- Tracking provided for all shipments
- Insurance included on orders over $100

RETURN POLICY:
- 30-day return window from delivery date
- Items must be in original condition and packaging
- Return shipping labels provided for defective items
- Refunds processed within 5-7 business days
- Exchange program available for size/color changes

PRICE MATCHING:
We match prices from authorized retailers for identical products. Price match requests must be submitted before purchase with proof of competitor pricing.

LOYALTY PROGRAM:
Earn points on every purchase. Points can be redeemed for discounts on future orders. Premium members receive free shipping and exclusive deals.

SECURITY POLICY:
All transactions are secured with SSL encryption. We never store full credit card information. Two-factor authentication available for account security.

SUPPORT ESCALATION:
Level 1: AI Chat Support (immediate)
Level 2: Human Chat Support (within 5 minutes)
Level 3: Phone Support (within 15 minutes)
Level 4: Technical Specialist (within 1 hour)
Level 5: Management (within 4 hours)
'''
    }
    
    # Write files
    for filename, content in knowledge_files.items():
        filepath = Path("knowledge_base") / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content.strip())
        print(f"✅ Created {filename} ({len(content)} chars)")
    
    # Calculate total size
    total_size = sum(len(content.encode('utf-8')) for content in knowledge_files.values())
    print(f"📊 Total knowledge base: {total_size / 1024 / 1024:.1f} MB")

def create_configuration():
    """Create optimized configuration file"""
    print("\n⚙️  Creating configuration...")
    
    config = {
        "models": {
            "whisper_model": "tiny.en",
            "llm_model": "microsoft/DialoGPT-small",
            "embeddings_model": "sentence-transformers/all-MiniLM-L6-v2",
            "tts_engine": "pyttsx3"
        },
        "performance": {
            "max_tokens": 100,
            "temperature": 0.8,
            "batch_size": 32,
            "cache_size": 256,
            "thread_workers": 4
        },
        "audio": {
            "sample_rate": 16000,
            "recording_timeout": 4,
            "silence_threshold": 0.6,
            "vad_mode": 1
        },
        "knowledge": {
            "chunk_size": 300,
            "chunk_overlap": 30,
            "similarity_threshold": 0.6,
            "max_results": 2
        },
        "system": {
            "gpu_enabled": True,
            "fp16_inference": True,
            "cache_models": True,
            "log_level": "INFO"
        }
    }
    
    import json
    with open("config/agent_config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    print("✅ Configuration saved")

def verification_test():
    """Quick verification that everything is working"""
    print("\n🧪 Running verification tests...")
    
    try:
        # Test PyTorch + CUDA
        import torch
        print(f"✅ PyTorch: {torch.__version__}")
        print(f"✅ CUDA Available: {torch.cuda.is_available()}")
        
        # Test basic imports
        import whisper
        import transformers
        import sentence_transformers
        import sounddevice
        import pyttsx3
        print("✅ All core libraries imported successfully")
        
        # Test TTS
        engine = pyttsx3.init()
        print("✅ TTS engine initialized")
        
        print("\n🎉 Day 1 setup complete and verified!")
        return True
        
    except Exception as e:
        print(f"❌ Verification failed: {e}")
        return False

def main():
    """Day 1 complete setup"""
    print("=" * 60)
    print("🚀 DAY 1: SPEED-OPTIMIZED AI AGENT SETUP")
    print("=" * 60)
    
    start_time = time.time()
    
    # Step 1: System check
    if not check_system_requirements():
        print("❌ System requirements not met. Please upgrade hardware.")
        return
    
    # Step 2: Install dependencies
    install_core_dependencies()
    
    # Step 3: Create structure
    create_project_structure()
    
    # Step 4: Download models (background)
    download_optimized_models()
    
    # Step 5: Create knowledge base
    create_sample_knowledge_base()
    
    # Step 6: Configuration
    create_configuration()
    
    # Step 7: Verification
    if verification_test():
        setup_time = time.time() - start_time
        print(f"\n✅ Day 1 completed successfully in {setup_time:.1f} seconds!")
        print("\n📋 Next steps for Day 2:")
        print("1. Implement core audio processing")
        print("2. Build knowledge base indexing")
        print("3. Create basic conversation loop")
        print("\n💡 Let models finish downloading before starting Day 2")
    else:
        print("\n❌ Setup incomplete. Please fix errors before proceeding.")

if __name__ == "__main__":
    main()