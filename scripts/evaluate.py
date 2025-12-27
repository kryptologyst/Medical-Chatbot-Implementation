#!/usr/bin/env python3
"""Evaluation script for medical chatbot."""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any, List
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.models.chatbot import MedicalChatbot
from src.data.generator import MedicalConversationGenerator
from src.metrics.evaluator import MedicalChatbotEvaluator
from src.utils import load_config, set_seed, setup_logging


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate medical chatbot")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/evaluation.yaml",
        help="Path to evaluation configuration file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/evaluation",
        help="Output directory for results"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="Number of samples to evaluate"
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


def generate_test_data(config: Dict[str, Any], num_samples: int) -> List[Dict[str, Any]]:
    """Generate test data for evaluation.
    
    Args:
        config: Configuration dictionary.
        num_samples: Number of samples to generate.
        
    Returns:
        List of test conversations.
    """
    generator = MedicalConversationGenerator(config)
    conversations = []
    
    for i in range(num_samples):
        conv = generator.generate_conversation()
        conversations.append(conv)
        
        if (i + 1) % 100 == 0:
            logging.info(f"Generated {i + 1} test samples")
    
    return conversations


def evaluate_chatbot(chatbot: MedicalChatbot, conversations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Evaluate chatbot on conversations.
    
    Args:
        chatbot: Medical chatbot instance.
        conversations: List of conversations to evaluate.
        
    Returns:
        List of evaluation results.
    """
    results = []
    
    for i, conv in enumerate(conversations):
        user_query = conv['user_query']
        reference_response = conv['response']
        
        # Get chatbot response
        chatbot_result = chatbot.chat(user_query, return_metadata=True)
        predicted_response = chatbot_result['response']
        
        # Store results
        result = {
            'user_query': user_query,
            'predicted_response': predicted_response,
            'reference_response': reference_response,
            'method': chatbot_result['method'],
            'safety_score': chatbot_result['safety_score'],
            'symptoms_detected': chatbot_result['symptoms_detected'],
            'phi_detected': chatbot_result['phi_detected'],
            'model_used': chatbot_result['model_used']
        }
        
        results.append(result)
        
        if (i + 1) % 100 == 0:
            logging.info(f"Evaluated {i + 1} conversations")
    
    return results


def main():
    """Main evaluation function."""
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
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize chatbot
    logging.info("Initializing medical chatbot...")
    chatbot = MedicalChatbot(config)
    
    # Generate test data
    logging.info(f"Generating {args.num_samples} test samples...")
    test_conversations = generate_test_data(config, args.num_samples)
    
    # Save test data
    test_data_path = output_dir / "test_data.json"
    with open(test_data_path, 'w') as f:
        json.dump(test_conversations, f, indent=2)
    logging.info(f"Saved test data to {test_data_path}")
    
    # Evaluate chatbot
    logging.info("Evaluating chatbot...")
    evaluation_results = evaluate_chatbot(chatbot, test_conversations)
    
    # Save evaluation results
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, 'w') as f:
        json.dump(evaluation_results, f, indent=2)
    logging.info(f"Saved evaluation results to {results_path}")
    
    # Compute metrics
    logging.info("Computing evaluation metrics...")
    evaluator = MedicalChatbotEvaluator(config)
    
    # Prepare data for metrics computation
    metrics_data = []
    for result in evaluation_results:
        metrics_data.append({
            'user_query': result['user_query'],
            'predicted_response': result['predicted_response'],
            'reference_response': result['reference_response']
        })
    
    # Compute metrics
    metrics_results = evaluator.evaluate_dataset(metrics_data)
    
    # Save metrics
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics_results, f, indent=2)
    logging.info(f"Saved metrics to {metrics_path}")
    
    # Generate report
    report_path = output_dir / "evaluation_report.md"
    evaluator.generate_report(metrics_results, str(report_path))
    logging.info(f"Generated evaluation report: {report_path}")
    
    # Safety compliance check
    logging.info("Performing safety compliance check...")
    safety_results = evaluator.check_safety_compliance(evaluation_results)
    
    # Save safety results
    safety_path = output_dir / "safety_compliance.json"
    with open(safety_path, 'w') as f:
        json.dump(safety_results, f, indent=2)
    logging.info(f"Saved safety compliance results to {safety_path}")
    
    # Print summary
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    print(f"Total conversations evaluated: {len(evaluation_results)}")
    print(f"Average safety score: {metrics_results.get('safety_score', {}).get('mean', 0):.3f}")
    print(f"Average medical accuracy: {metrics_results.get('medical_accuracy', {}).get('mean', 0):.3f}")
    print(f"Safety compliance rate: {safety_results.get('compliance_rate', 0):.3f}")
    print(f"Safety issues found: {safety_results.get('safety_issues_count', 0)}")
    
    if 'rouge1' in metrics_results:
        print(f"ROUGE-1 score: {metrics_results['rouge1']['mean']:.3f}")
    
    if 'bleu' in metrics_results:
        print(f"BLEU score: {metrics_results['bleu']['mean']:.3f}")
    
    print(f"\nResults saved to: {output_dir}")
    print("="*50)


if __name__ == "__main__":
    main()
