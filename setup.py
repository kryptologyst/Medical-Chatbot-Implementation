#!/usr/bin/env python3
"""Setup script for medical chatbot project."""

import subprocess
import sys
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def main():
    """Main setup function."""
    print("🏥 Medical Chatbot Setup")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 10):
        print("✗ Python 3.10+ is required")
        sys.exit(1)
    
    print(f"✓ Python {sys.version.split()[0]} detected")
    
    # Install dependencies
    commands = [
        ("pip install --upgrade pip", "Upgrading pip"),
        ("pip install -e .", "Installing medical chatbot package"),
        ("pip install -e \".[dev]\"", "Installing development dependencies"),
    ]
    
    for command, description in commands:
        if not run_command(command, description):
            print(f"✗ Setup failed at: {description}")
            sys.exit(1)
    
    # Create necessary directories
    directories = [
        "data",
        "logs", 
        "results",
        "assets",
        "checkpoints"
    ]
    
    print("🔄 Creating directories...")
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✓ Created directory: {directory}")
    
    # Generate sample data
    print("🔄 Generating sample data...")
    if run_command("python scripts/generate_data.py --num-conversations 1000", "Generating sample conversations"):
        print("✓ Sample data generated")
    else:
        print("⚠️  Sample data generation failed (optional)")
    
    # Run tests
    print("🔄 Running tests...")
    if run_command("pytest tests/ -v", "Running test suite"):
        print("✓ All tests passed")
    else:
        print("⚠️  Some tests failed (check output above)")
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run the demo: streamlit run demo/app.py")
    print("2. Try the example: python example.py")
    print("3. Generate more data: python scripts/generate_data.py --num-conversations 10000")
    print("4. Run evaluation: python scripts/evaluate.py")
    print("\n⚠️  Remember: This is for research purposes only!")
    print("   Not intended for clinical use or medical advice.")
    print("=" * 50)


if __name__ == "__main__":
    main()
