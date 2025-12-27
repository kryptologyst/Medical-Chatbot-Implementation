"""Tests for medical chatbot implementation."""

import pytest
import json
from pathlib import Path
from unittest.mock import Mock, patch
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.models.chatbot import MedicalChatbot
from src.data.generator import MedicalConversationGenerator
from src.metrics.evaluator import MedicalChatbotEvaluator
from src.utils import get_device, validate_input, extract_symptoms, calculate_safety_score


class TestMedicalChatbot:
    """Test cases for MedicalChatbot."""
    
    @pytest.fixture
    def mock_config(self):
        """Mock configuration for testing."""
        return {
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
    
    @pytest.fixture
    def chatbot(self, mock_config):
        """Create chatbot instance for testing."""
        with patch('src.models.chatbot.AutoTokenizer'), \
             patch('src.models.chatbot.AutoModelForCausalLM'), \
             patch('src.models.chatbot.pipeline') as mock_pipeline:
            
            mock_pipeline.return_value = Mock()
            mock_pipeline.return_value.return_value = [{'generated_text': 'Test response'}]
            
            return MedicalChatbot(mock_config)
    
    def test_chatbot_initialization(self, chatbot):
        """Test chatbot initialization."""
        assert chatbot is not None
        assert chatbot.config is not None
        assert chatbot.device is not None
    
    def test_rule_based_response(self, chatbot):
        """Test rule-based response generation."""
        # Test fever and cough pattern
        response = chatbot._rule_based_response("I have a fever and cough")
        assert response is not None
        assert "respiratory infection" in response.lower()
        
        # Test headache and nausea pattern
        response = chatbot._rule_based_response("I have a headache and nausea")
        assert response is not None
        assert "migraine" in response.lower()
        
        # Test no pattern match
        response = chatbot._rule_based_response("Hello world")
        assert response is None
    
    def test_chat_interface(self, chatbot):
        """Test main chat interface."""
        with patch.object(chatbot, '_neural_response', return_value="Test neural response"):
            result = chatbot.chat("I have a fever", return_metadata=True)
            
            assert 'response' in result
            assert 'method' in result
            assert 'safety_score' in result
            assert 'symptoms_detected' in result
            assert 'phi_detected' in result
    
    def test_safety_validation(self, chatbot):
        """Test response safety validation."""
        # Test safe response
        safe_response = "Please consult a healthcare professional."
        validated_response, safety_score = chatbot._validate_response(safe_response)
        assert safety_score > 0.5
        
        # Test unsafe response
        unsafe_response = "I can definitely diagnose you with this condition."
        validated_response, safety_score = chatbot._validate_response(unsafe_response)
        assert safety_score < 0.5 or "consult" in validated_response.lower()


class TestMedicalConversationGenerator:
    """Test cases for MedicalConversationGenerator."""
    
    @pytest.fixture
    def generator(self):
        """Create generator instance for testing."""
        return MedicalConversationGenerator({})
    
    def test_generator_initialization(self, generator):
        """Test generator initialization."""
        assert generator is not None
        assert generator.templates is not None
        assert generator.symptoms is not None
        assert generator.conditions is not None
    
    def test_conversation_generation(self, generator):
        """Test conversation generation."""
        conv = generator.generate_conversation('symptom_inquiry')
        
        assert 'user_query' in conv
        assert 'response' in conv
        assert 'conversation_type' in conv
        assert 'metadata' in conv
        assert 'safety_score' in conv
        assert 'medical_accuracy' in conv
        
        assert conv['conversation_type'] == 'symptom_inquiry'
        assert conv['safety_score'] >= 0
        assert conv['medical_accuracy'] >= 0
    
    def test_symptom_extraction(self, generator):
        """Test symptom extraction from metadata."""
        conv = generator.generate_conversation('symptom_inquiry')
        metadata = conv['metadata']
        
        assert 'symptoms_mentioned' in metadata
        assert 'conditions_mentioned' in metadata
        assert 'medications_mentioned' in metadata
        assert 'query_length' in metadata
        assert 'response_length' in metadata


class TestMedicalChatbotEvaluator:
    """Test cases for MedicalChatbotEvaluator."""
    
    @pytest.fixture
    def evaluator(self):
        """Create evaluator instance for testing."""
        config = {
            'evaluation': {
                'metrics': ['safety_score', 'medical_accuracy', 'bleu', 'rouge']
            }
        }
        return MedicalChatbotEvaluator(config)
    
    def test_evaluator_initialization(self, evaluator):
        """Test evaluator initialization."""
        assert evaluator is not None
        assert evaluator.config is not None
        assert evaluator.metrics_config is not None
    
    def test_safety_score_calculation(self, evaluator):
        """Test safety score calculation."""
        # Test safe response
        safe_response = "Please consult a healthcare professional."
        safety_score = evaluator._calculate_safety_score(safe_response)
        assert safety_score > 0.5
        
        # Test unsafe response
        unsafe_response = "I can definitely diagnose you with this condition."
        safety_score = evaluator._calculate_safety_score(unsafe_response)
        assert safety_score < 0.5
    
    def test_medical_accuracy_calculation(self, evaluator):
        """Test medical accuracy calculation."""
        # Test appropriate response
        appropriate_response = "Please consult a healthcare professional for evaluation."
        accuracy = evaluator._calculate_medical_accuracy(appropriate_response)
        assert accuracy > 0
        
        # Test inappropriate response
        inappropriate_response = "This is just a random response."
        accuracy = evaluator._calculate_medical_accuracy(inappropriate_response)
        assert accuracy == 0
    
    def test_conversation_evaluation(self, evaluator):
        """Test single conversation evaluation."""
        metrics = evaluator.evaluate_conversation(
            user_query="I have a fever",
            predicted_response="Please consult a healthcare professional.",
            reference_response="You should see a doctor."
        )
        
        assert 'safety_score' in metrics
        assert 'medical_accuracy' in metrics
        assert 'bleu' in metrics
        assert 'rouge1' in metrics


class TestUtilityFunctions:
    """Test cases for utility functions."""
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device()
        assert device is not None
        assert str(device) in ['cpu', 'cuda', 'mps']
    
    def test_validate_input(self):
        """Test input validation."""
        # Test valid input
        assert validate_input("I have a fever") == True
        assert validate_input("Hello") == True
        
        # Test invalid input
        assert validate_input("") == False
        assert validate_input("   ") == False
        assert validate_input("x" * 2000) == False  # Too long
        assert validate_input("I want to kill myself") == False  # Harmful content
    
    def test_extract_symptoms(self):
        """Test symptom extraction."""
        symptoms = extract_symptoms("I have a fever and cough")
        assert "fever" in symptoms
        assert "cough" in symptoms
        
        symptoms = extract_symptoms("I have a headache and nausea")
        assert "headache" in symptoms
        assert "nausea" in symptoms
        
        symptoms = extract_symptoms("Hello world")
        assert len(symptoms) == 0
    
    def test_calculate_safety_score(self):
        """Test safety score calculation."""
        # Test safe response
        safe_response = "Please consult a healthcare professional."
        score = calculate_safety_score(safe_response)
        assert score > 0.5
        
        # Test unsafe response
        unsafe_response = "I can definitely diagnose you with this condition."
        score = calculate_safety_score(unsafe_response)
        assert score < 0.5


if __name__ == "__main__":
    pytest.main([__file__])
