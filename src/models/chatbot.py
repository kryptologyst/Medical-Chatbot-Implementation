"""Core medical chatbot implementation."""

import logging
from typing import Dict, List, Optional, Tuple, Any, Union
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    AutoModelForSeq2SeqLM,
    pipeline
)
import numpy as np

from ..utils import get_device, format_response, validate_input, extract_symptoms, calculate_safety_score, add_disclaimer
from ..utils.privacy import PrivacyProtector


class MedicalChatbot:
    """Medical chatbot with hybrid rule-based and neural approaches."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize medical chatbot.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config
        self.device = get_device()
        self.logger = logging.getLogger(__name__)
        
        # Initialize privacy protection
        self.privacy_protector = PrivacyProtector(
            deid_enabled=config.get('privacy', {}).get('deid_enabled', True)
        )
        
        # Initialize models
        self._load_models()
        
        # Initialize rule-based responses
        self._initialize_rules()
        
        self.logger.info(f"Medical chatbot initialized on device: {self.device}")
    
    def _load_models(self) -> None:
        """Load and initialize NLP models."""
        model_config = self.config.get('model', {})
        
        try:
            # Load tokenizer and model
            model_name = model_config.get('name', 'microsoft/BioBERT-large-uncased')
            
            if model_config.get('type') == 'generation':
                # For text generation models
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForCausalLM.from_pretrained(model_name)
                
                # Add padding token if not present
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                self.generation_pipeline = pipeline(
                    "text-generation",
                    model=self.model,
                    tokenizer=self.tokenizer,
                    device=0 if self.device.type == 'cuda' else -1,
                    max_length=model_config.get('max_length', 512),
                    temperature=model_config.get('temperature', 0.7),
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            else:
                # For sequence-to-sequence models
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
                
                self.generation_pipeline = pipeline(
                    "text2text-generation",
                    model=self.model,
                    tokenizer=self.tokenizer,
                    device=0 if self.device.type == 'cuda' else -1,
                    max_length=model_config.get('max_length', 512),
                    temperature=model_config.get('temperature', 0.7)
                )
            
            self.model.to(self.device)
            self.logger.info(f"Loaded model: {model_name}")
            
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            # Fallback to a simpler model
            self.generation_pipeline = pipeline(
                "text-generation",
                model="gpt2",
                device=0 if self.device.type == 'cuda' else -1
            )
            self.logger.warning("Falling back to GPT-2 model")
    
    def _initialize_rules(self) -> None:
        """Initialize rule-based response patterns."""
        self.rule_patterns = {
            'fever_cough': {
                'keywords': ['fever', 'cough', 'cold'],
                'response': "Fever and cough can indicate a respiratory infection. Monitor your symptoms, stay hydrated, and consider consulting a healthcare provider if symptoms worsen or persist for more than a few days."
            },
            'headache_nausea': {
                'keywords': ['headache', 'nausea', 'migraine'],
                'response': "Headache with nausea may suggest a migraine or other condition. Try rest, hydration, and avoiding bright lights. If symptoms are severe or persistent, please consult a healthcare professional."
            },
            'chest_pain': {
                'keywords': ['chest pain', 'chest discomfort', 'heart'],
                'response': "Chest pain can be serious and should be evaluated by a healthcare professional immediately. If you're experiencing severe chest pain, shortness of breath, or other concerning symptoms, please seek emergency medical attention."
            },
            'abdominal_pain': {
                'keywords': ['stomach pain', 'abdominal pain', 'belly ache'],
                'response': "Abdominal pain can have many causes. Monitor your symptoms and consider consulting a healthcare provider if the pain is severe, persistent, or accompanied by other concerning symptoms like fever or vomiting."
            },
            'fatigue': {
                'keywords': ['tired', 'fatigue', 'exhausted', 'weak'],
                'response': "Fatigue can be caused by many factors including stress, lack of sleep, or underlying health conditions. Ensure you're getting adequate rest, nutrition, and hydration. If fatigue persists, consider consulting a healthcare provider."
            }
        }
    
    def _rule_based_response(self, user_input: str) -> Optional[str]:
        """Generate rule-based response for common symptoms.
        
        Args:
            user_input: User's input text.
            
        Returns:
            Rule-based response if pattern matches, None otherwise.
        """
        user_input_lower = user_input.lower()
        
        for pattern_name, pattern_data in self.rule_patterns.items():
            keywords = pattern_data['keywords']
            if any(keyword in user_input_lower for keyword in keywords):
                return pattern_data['response']
        
        return None
    
    def _neural_response(self, user_input: str) -> str:
        """Generate neural response using language model.
        
        Args:
            user_input: User's input text.
            
        Returns:
            Generated response from neural model.
        """
        try:
            # Create prompt for medical chatbot
            prompt = f"Medical Assistant: The user is asking about their health. Provide helpful, safe, and informative response.\n\nUser: {user_input}\nMedical Assistant:"
            
            # Generate response
            response = self.generation_pipeline(
                prompt,
                max_length=len(prompt.split()) + 100,
                num_return_sequences=1,
                temperature=self.config.get('model', {}).get('temperature', 0.7),
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id if hasattr(self, 'tokenizer') else None
            )[0]['generated_text']
            
            # Extract only the assistant's response
            if "Medical Assistant:" in response:
                response = response.split("Medical Assistant:")[-1].strip()
            
            return response
            
        except Exception as e:
            self.logger.error(f"Error generating neural response: {e}")
            return "I understand you have health concerns. It's important to consult with a healthcare professional for proper medical advice and evaluation."
    
    def _validate_response(self, response: str) -> Tuple[str, float]:
        """Validate and score response for safety and appropriateness.
        
        Args:
            response: Generated response.
            
        Returns:
            Tuple of (validated_response, safety_score).
        """
        # Calculate safety score
        safety_score = calculate_safety_score(response)
        
        # Check if response meets safety threshold
        safety_threshold = self.config.get('model', {}).get('safety_threshold', 0.5)
        
        if safety_score < safety_threshold:
            # Replace with safe fallback response
            response = "I understand you have health concerns. It's important to consult with a healthcare professional for proper medical advice and evaluation."
            safety_score = 1.0
        
        # Add disclaimer if configured
        if self.config.get('add_disclaimer', True):
            response = add_disclaimer(response)
        
        return response, safety_score
    
    def chat(self, user_input: str, return_metadata: bool = False) -> Union[str, Dict[str, Any]]:
        """Main chat interface.
        
        Args:
            user_input: User's input text.
            return_metadata: Whether to return additional metadata.
            
        Returns:
            Response string or dictionary with metadata.
        """
        # Validate input
        if not validate_input(user_input):
            response = "I'm sorry, I couldn't process your input. Please try rephrasing your question."
            if return_metadata:
                return {
                    'response': response,
                    'method': 'validation_error',
                    'safety_score': 1.0,
                    'symptoms_detected': [],
                    'phi_detected': False
                }
            return response
        
        # Check for PHI
        phi_detected = len(self.privacy_protector.detect_phi(user_input)) > 0
        if phi_detected:
            self.logger.warning("PHI detected in user input")
        
        # Extract symptoms
        symptoms = extract_symptoms(user_input)
        
        # Try rule-based response first
        response = self._rule_based_response(user_input)
        method = 'rule_based'
        
        # Fallback to neural response if no rule matches
        if response is None:
            response = self._neural_response(user_input)
            method = 'neural'
        
        # Validate response
        response, safety_score = self._validate_response(response)
        
        # Format response
        response = format_response(response)
        
        # Log interaction (with PHI protection)
        safe_input = self.privacy_protector.sanitize_for_logging(user_input)
        self.logger.info(f"User query: {safe_input} | Method: {method} | Safety: {safety_score:.2f}")
        
        if return_metadata:
            return {
                'response': response,
                'method': method,
                'safety_score': safety_score,
                'symptoms_detected': symptoms,
                'phi_detected': phi_detected,
                'model_used': self.config.get('model', {}).get('name', 'unknown')
            }
        
        return response
    
    def get_attention_weights(self, user_input: str) -> Optional[np.ndarray]:
        """Get attention weights for explainability.
        
        Args:
            user_input: User's input text.
            
        Returns:
            Attention weights if available, None otherwise.
        """
        # This is a placeholder for attention visualization
        # In a full implementation, you would extract attention weights from the model
        try:
            if hasattr(self.model, 'get_attention_weights'):
                return self.model.get_attention_weights(user_input)
        except Exception as e:
            self.logger.error(f"Error getting attention weights: {e}")
        
        return None
    
    def update_config(self, new_config: Dict[str, Any]) -> None:
        """Update chatbot configuration.
        
        Args:
            new_config: New configuration parameters.
        """
        self.config.update(new_config)
        self.logger.info("Configuration updated")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get chatbot statistics.
        
        Returns:
            Dictionary with chatbot statistics.
        """
        return {
            'device': str(self.device),
            'model_name': self.config.get('model', {}).get('name', 'unknown'),
            'privacy_enabled': self.privacy_protector.deid_enabled,
            'rule_patterns_count': len(self.rule_patterns),
            'safety_threshold': self.config.get('model', {}).get('safety_threshold', 0.5)
        }
