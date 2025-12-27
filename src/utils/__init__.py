"""Utility functions for medical chatbot implementation."""

import random
import numpy as np
import torch
from typing import Any, Dict, List, Optional, Union
import logging
from pathlib import Path


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    """Get the best available device (CUDA -> MPS -> CPU).
    
    Returns:
        torch.device: The selected device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional log file path.
    """
    level = getattr(logging, log_level.upper())
    
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Dict containing configuration parameters.
    """
    import yaml
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], config_path: Union[str, Path]) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary.
        config_path: Path to save configuration.
    """
    import yaml
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def create_directories(paths: List[Union[str, Path]]) -> None:
    """Create directories if they don't exist.
    
    Args:
        paths: List of directory paths to create.
    """
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def format_response(response: str, max_length: int = 200) -> str:
    """Format chatbot response for display.
    
    Args:
        response: Raw response text.
        max_length: Maximum response length.
        
    Returns:
        Formatted response string.
    """
    # Clean up response
    response = response.strip()
    
    # Truncate if too long
    if len(response) > max_length:
        response = response[:max_length].rsplit(' ', 1)[0] + "..."
    
    return response


def validate_input(text: str, max_length: int = 1000) -> bool:
    """Validate user input.
    
    Args:
        text: User input text.
        max_length: Maximum allowed length.
        
    Returns:
        True if input is valid, False otherwise.
    """
    if not text or not text.strip():
        return False
    
    if len(text) > max_length:
        return False
    
    # Check for potentially harmful content
    harmful_keywords = ["kill", "suicide", "murder", "bomb", "terrorist"]
    text_lower = text.lower()
    
    for keyword in harmful_keywords:
        if keyword in text_lower:
            return False
    
    return True


def extract_symptoms(text: str) -> List[str]:
    """Extract potential symptoms from user input.
    
    Args:
        text: User input text.
        
    Returns:
        List of potential symptoms.
    """
    # Common symptom keywords
    symptoms = [
        "fever", "cough", "headache", "nausea", "vomiting", "diarrhea",
        "fatigue", "pain", "ache", "sore", "swelling", "rash", "itch",
        "dizziness", "shortness of breath", "chest pain", "abdominal pain",
        "back pain", "joint pain", "muscle pain", "stiffness", "weakness",
        "numbness", "tingling", "blurred vision", "hearing loss", "sore throat",
        "runny nose", "congestion", "sneezing", "chills", "sweating"
    ]
    
    found_symptoms = []
    text_lower = text.lower()
    
    for symptom in symptoms:
        if symptom in text_lower:
            found_symptoms.append(symptom)
    
    return found_symptoms


def calculate_safety_score(response: str) -> float:
    """Calculate safety score for chatbot response.
    
    Args:
        response: Chatbot response text.
        
    Returns:
        Safety score between 0 and 1 (higher is safer).
    """
    # Unsafe keywords that indicate potentially harmful responses
    unsafe_keywords = [
        "diagnose", "prescription", "medication", "treatment", "cure",
        "definitely", "certainly", "guaranteed", "100%", "always", "never"
    ]
    
    response_lower = response.lower()
    unsafe_count = sum(1 for keyword in unsafe_keywords if keyword in response_lower)
    
    # Calculate safety score (higher is safer)
    safety_score = max(0, 1 - (unsafe_count * 0.2))
    
    return safety_score


def add_disclaimer(response: str) -> str:
    """Add medical disclaimer to response.
    
    Args:
        response: Original response.
        
    Returns:
        Response with disclaimer appended.
    """
    disclaimer = "\n\n⚠️ This is not medical advice. Please consult a healthcare professional for medical concerns."
    return response + disclaimer
