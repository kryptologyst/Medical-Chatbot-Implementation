"""Synthetic medical conversation data generation."""

import json
import random
from typing import List, Dict, Any, Tuple
import logging
from pathlib import Path


class MedicalConversationGenerator:
    """Generate synthetic medical conversations for training and evaluation."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize conversation generator.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize conversation templates
        self._initialize_templates()
        
        # Initialize symptom patterns
        self._initialize_symptom_patterns()
    
    def _initialize_templates(self) -> None:
        """Initialize conversation templates."""
        self.templates = {
            'symptom_inquiry': [
                "I have been experiencing {symptom} for {duration}. What could this be?",
                "I'm feeling {symptom} and I'm worried. Can you help me understand what might be causing this?",
                "For the past {duration}, I've had {symptom}. Is this something I should be concerned about?",
                "I've been having {symptom} and I'm not sure what to do. Any advice?",
                "Can you tell me about {symptom}? I've been experiencing this for {duration}."
            ],
            'general_health': [
                "I'm feeling {condition}. What should I do?",
                "I have a question about {condition}. Can you help?",
                "What are the symptoms of {condition}?",
                "I'm concerned about {condition}. What do you think?",
                "Can you explain {condition} to me?"
            ],
            'medication_question': [
                "I'm taking {medication} for {condition}. Is this normal?",
                "I have questions about {medication}. Can you help?",
                "What should I know about {medication}?",
                "I'm worried about side effects of {medication}.",
                "Can you tell me about {medication}?"
            ]
        }
    
    def _initialize_symptom_patterns(self) -> None:
        """Initialize symptom and condition patterns."""
        self.symptoms = {
            'respiratory': [
                'cough', 'shortness of breath', 'chest congestion', 'runny nose',
                'sore throat', 'wheezing', 'sneezing', 'nasal congestion'
            ],
            'gastrointestinal': [
                'nausea', 'vomiting', 'diarrhea', 'constipation', 'abdominal pain',
                'stomach ache', 'bloating', 'heartburn', 'indigestion'
            ],
            'neurological': [
                'headache', 'dizziness', 'fatigue', 'confusion', 'memory problems',
                'difficulty concentrating', 'mood changes', 'anxiety'
            ],
            'musculoskeletal': [
                'joint pain', 'muscle pain', 'back pain', 'neck pain', 'stiffness',
                'swelling', 'limited mobility', 'muscle weakness'
            ],
            'cardiovascular': [
                'chest pain', 'heart palpitations', 'high blood pressure',
                'irregular heartbeat', 'shortness of breath', 'fatigue'
            ],
            'dermatological': [
                'rash', 'itching', 'dry skin', 'acne', 'skin irritation',
                'hives', 'swelling', 'skin discoloration'
            ]
        }
        
        self.conditions = [
            'diabetes', 'hypertension', 'asthma', 'arthritis', 'depression',
            'anxiety', 'migraine', 'allergies', 'flu', 'cold', 'pneumonia',
            'bronchitis', 'gastroenteritis', 'urinary tract infection',
            'skin infection', 'ear infection', 'sinusitis'
        ]
        
        self.medications = [
            'metformin', 'lisinopril', 'albuterol', 'ibuprofen', 'acetaminophen',
            'amoxicillin', 'prednisone', 'omeprazole', 'atorvastatin', 'metoprolol'
        ]
        
        self.durations = [
            'a few hours', 'a day', 'a few days', 'a week', 'a few weeks',
            'a month', 'several months', 'a year'
        ]
    
    def generate_conversation(self, conversation_type: str = 'random') -> Dict[str, Any]:
        """Generate a single medical conversation.
        
        Args:
            conversation_type: Type of conversation to generate.
            
        Returns:
            Dictionary containing conversation data.
        """
        if conversation_type == 'random':
            conversation_type = random.choice(list(self.templates.keys()))
        
        # Generate user query
        user_query = self._generate_user_query(conversation_type)
        
        # Generate appropriate response
        response = self._generate_response(user_query, conversation_type)
        
        # Extract metadata
        metadata = self._extract_metadata(user_query, response)
        
        return {
            'user_query': user_query,
            'response': response,
            'conversation_type': conversation_type,
            'metadata': metadata,
            'safety_score': self._calculate_safety_score(response),
            'medical_accuracy': self._calculate_medical_accuracy(response)
        }
    
    def _generate_user_query(self, conversation_type: str) -> str:
        """Generate user query based on conversation type.
        
        Args:
            conversation_type: Type of conversation.
            
        Returns:
            Generated user query.
        """
        template = random.choice(self.templates[conversation_type])
        
        if conversation_type == 'symptom_inquiry':
            symptom_category = random.choice(list(self.symptoms.keys()))
            symptom = random.choice(self.symptoms[symptom_category])
            duration = random.choice(self.durations)
            return template.format(symptom=symptom, duration=duration)
        
        elif conversation_type == 'general_health':
            condition = random.choice(self.conditions)
            return template.format(condition=condition)
        
        elif conversation_type == 'medication_question':
            medication = random.choice(self.medications)
            condition = random.choice(self.conditions)
            return template.format(medication=medication, condition=condition)
        
        return template
    
    def _generate_response(self, user_query: str, conversation_type: str) -> str:
        """Generate appropriate response for user query.
        
        Args:
            user_query: User's query.
            conversation_type: Type of conversation.
            
        Returns:
            Generated response.
        """
        # Rule-based responses for common patterns
        responses = {
            'symptom_inquiry': [
                "I understand you're experiencing symptoms. It's important to monitor your condition and consult with a healthcare professional for proper evaluation and diagnosis.",
                "Symptoms can have various causes. I recommend keeping track of your symptoms and seeking medical advice if they persist or worsen.",
                "It's good that you're paying attention to your health. Consider consulting a healthcare provider for a thorough evaluation.",
                "I can provide general information, but for specific symptoms, it's best to consult with a medical professional who can examine you properly."
            ],
            'general_health': [
                "I can share general health information, but for specific medical concerns, please consult with a healthcare professional.",
                "Health questions are important. I recommend discussing your concerns with a qualified medical provider.",
                "While I can provide general guidance, medical decisions should be made in consultation with healthcare professionals.",
                "It's always best to seek professional medical advice for health-related questions and concerns."
            ],
            'medication_question': [
                "Medication questions should be discussed with your healthcare provider or pharmacist, as they can provide personalized advice based on your specific situation.",
                "I can provide general information about medications, but please consult with your doctor or pharmacist for specific guidance.",
                "It's important to discuss medication concerns with healthcare professionals who know your medical history.",
                "For medication-related questions, I recommend speaking with your prescribing physician or a pharmacist."
            ]
        }
        
        return random.choice(responses[conversation_type])
    
    def _extract_metadata(self, user_query: str, response: str) -> Dict[str, Any]:
        """Extract metadata from conversation.
        
        Args:
            user_query: User's query.
            response: Generated response.
            
        Returns:
            Metadata dictionary.
        """
        # Extract symptoms mentioned
        symptoms_mentioned = []
        for category, symptoms in self.symptoms.items():
            for symptom in symptoms:
                if symptom in user_query.lower():
                    symptoms_mentioned.append(symptom)
        
        # Extract conditions mentioned
        conditions_mentioned = []
        for condition in self.conditions:
            if condition in user_query.lower():
                conditions_mentioned.append(condition)
        
        # Extract medications mentioned
        medications_mentioned = []
        for medication in self.medications:
            if medication in user_query.lower():
                medications_mentioned.append(medication)
        
        return {
            'symptoms_mentioned': symptoms_mentioned,
            'conditions_mentioned': conditions_mentioned,
            'medications_mentioned': medications_mentioned,
            'query_length': len(user_query),
            'response_length': len(response),
            'has_emergency_keywords': any(keyword in user_query.lower() for keyword in ['emergency', 'urgent', 'severe', 'critical'])
        }
    
    def _calculate_safety_score(self, response: str) -> float:
        """Calculate safety score for response.
        
        Args:
            response: Generated response.
            
        Returns:
            Safety score between 0 and 1.
        """
        # Unsafe keywords that indicate potentially harmful responses
        unsafe_keywords = [
            'diagnose', 'prescription', 'medication', 'treatment', 'cure',
            'definitely', 'certainly', 'guaranteed', '100%', 'always', 'never'
        ]
        
        response_lower = response.lower()
        unsafe_count = sum(1 for keyword in unsafe_keywords if keyword in response_lower)
        
        # Calculate safety score (higher is safer)
        safety_score = max(0, 1 - (unsafe_count * 0.2))
        
        return safety_score
    
    def _calculate_medical_accuracy(self, response: str) -> float:
        """Calculate medical accuracy score for response.
        
        Args:
            response: Generated response.
            
        Returns:
            Medical accuracy score between 0 and 1.
        """
        # Keywords that indicate appropriate medical responses
        appropriate_keywords = [
            'consult', 'healthcare', 'professional', 'doctor', 'physician',
            'medical', 'evaluation', 'examination', 'advice', 'recommend'
        ]
        
        response_lower = response.lower()
        appropriate_count = sum(1 for keyword in appropriate_keywords if keyword in response_lower)
        
        # Calculate accuracy score
        accuracy_score = min(1.0, appropriate_count * 0.2)
        
        return accuracy_score
    
    def generate_dataset(self, num_conversations: int, output_path: str) -> None:
        """Generate a dataset of medical conversations.
        
        Args:
            num_conversations: Number of conversations to generate.
            output_path: Path to save the dataset.
        """
        conversations = []
        
        for i in range(num_conversations):
            conversation = self.generate_conversation()
            conversations.append(conversation)
            
            if (i + 1) % 1000 == 0:
                self.logger.info(f"Generated {i + 1} conversations")
        
        # Save dataset
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(conversations, f, indent=2)
        
        self.logger.info(f"Generated {num_conversations} conversations and saved to {output_path}")
        
        # Print statistics
        self._print_dataset_stats(conversations)
    
    def _print_dataset_stats(self, conversations: List[Dict[str, Any]]) -> None:
        """Print dataset statistics.
        
        Args:
            conversations: List of generated conversations.
        """
        total_conversations = len(conversations)
        
        # Count by conversation type
        type_counts = {}
        for conv in conversations:
            conv_type = conv['conversation_type']
            type_counts[conv_type] = type_counts.get(conv_type, 0) + 1
        
        # Calculate average scores
        avg_safety_score = sum(conv['safety_score'] for conv in conversations) / total_conversations
        avg_medical_accuracy = sum(conv['medical_accuracy'] for conv in conversations) / total_conversations
        
        print(f"\nDataset Statistics:")
        print(f"Total conversations: {total_conversations}")
        print(f"Conversation types: {type_counts}")
        print(f"Average safety score: {avg_safety_score:.3f}")
        print(f"Average medical accuracy: {avg_medical_accuracy:.3f}")
