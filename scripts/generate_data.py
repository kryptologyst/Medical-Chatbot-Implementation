#!/usr/bin/env python3
"""Data generation script for medical chatbot."""

import argparse
import json
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.generator import MedicalConversationGenerator
from src.utils import load_config, set_seed, setup_logging


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Generate synthetic medical conversation data")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/synthetic_conversations.json",
        help="Output path for generated data"
    )
    parser.add_argument(
        "--num-conversations",
        type=int,
        default=10000,
        help="Number of conversations to generate"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    return parser.parse_args()


def main():
    """Main data generation function."""
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(log_level)
    
    # Load configuration
    config_path = Path(args.config)
    if not config_path.exists():
        logging.error(f"Configuration file not found: {config_path}")
        return
    
    config = load_config(config_path)
    logging.info(f"Loaded configuration from {config_path}")
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize generator
    logging.info("Initializing conversation generator...")
    generator = MedicalConversationGenerator(config)
    
    # Generate dataset
    logging.info(f"Generating {args.num_conversations} conversations...")
    generator.generate_dataset(args.num_conversations, str(output_path))
    
    logging.info(f"Data generation completed. Output saved to: {output_path}")
    
    # Print summary
    print("\n" + "="*50)
    print("DATA GENERATION SUMMARY")
    print("="*50)
    print(f"Total conversations generated: {args.num_conversations}")
    print(f"Output file: {output_path}")
    print(f"File size: {output_path.stat().st_size / (1024*1024):.2f} MB")
    print("="*50)


if __name__ == "__main__":
    main()
