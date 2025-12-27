#!/usr/bin/env python3
"""Simple example script demonstrating the medical chatbot."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.models.chatbot import MedicalChatbot
from src.utils import load_config, set_seed, setup_logging


def main():
    """Main demonstration function."""
    # Setup
    set_seed(42)
    setup_logging("INFO")
    
    print("🏥 Medical Chatbot Demo")
    print("=" * 50)
    print("⚠️  DISCLAIMER: This is for research purposes only.")
    print("   Not intended for clinical use or medical advice.")
    print("=" * 50)
    
    # Load configuration
    try:
        config_path = Path(__file__).parent / "configs" / "default.yaml"
        config = load_config(config_path)
        print(f"✓ Loaded configuration from {config_path}")
    except Exception as e:
        print(f"✗ Error loading configuration: {e}")
        print("Using default configuration...")
        config = {
            'model': {
                'name': 'gpt2',
                'type': 'generation',
                'max_length': 512,
                'temperature': 0.7,
                'safety_threshold': 0.5
            },
            'privacy': {
                'deid_enabled': True
            },
            'add_disclaimer': True
        }
    
    # Initialize chatbot
    try:
        print("🔄 Initializing medical chatbot...")
        chatbot = MedicalChatbot(config)
        print("✓ Chatbot initialized successfully!")
    except Exception as e:
        print(f"✗ Error initializing chatbot: {e}")
        return
    
    # Display chatbot stats
    stats = chatbot.get_stats()
    print(f"\n📊 Chatbot Statistics:")
    print(f"   Device: {stats['device']}")
    print(f"   Model: {stats['model_name']}")
    print(f"   Privacy Enabled: {stats['privacy_enabled']}")
    print(f"   Rule Patterns: {stats['rule_patterns_count']}")
    
    # Interactive demo
    print(f"\n💬 Interactive Demo")
    print("Type 'quit' to exit, 'stats' for statistics, 'help' for help")
    print("-" * 50)
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            elif user_input.lower() == 'stats':
                stats = chatbot.get_stats()
                print(f"\n📊 Current Stats:")
                for key, value in stats.items():
                    print(f"   {key}: {value}")
                continue
            
            elif user_input.lower() == 'help':
                print(f"\n❓ Help:")
                print(f"   - Ask about symptoms: 'I have a fever and cough'")
                print(f"   - General health questions: 'What are the symptoms of flu?'")
                print(f"   - Medication questions: 'Tell me about ibuprofen'")
                print(f"   - Type 'stats' for chatbot statistics")
                print(f"   - Type 'quit' to exit")
                continue
            
            elif not user_input:
                continue
            
            # Get chatbot response
            print("🤖 Medical Assistant: ", end="", flush=True)
            
            result = chatbot.chat(user_input, return_metadata=True)
            print(result['response'])
            
            # Show metadata
            print(f"\n📈 Response Details:")
            print(f"   Method: {result['method']}")
            print(f"   Safety Score: {result['safety_score']:.2f}")
            print(f"   Symptoms Detected: {result['symptoms_detected']}")
            print(f"   PHI Detected: {result['phi_detected']}")
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n✗ Error: {e}")
            continue


if __name__ == "__main__":
    main()
