"""Privacy and de-identification utilities for medical chatbot."""

import re
from typing import List, Dict, Any, Optional
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine


class PrivacyProtector:
    """Privacy protection and de-identification for medical text."""
    
    def __init__(self, deid_enabled: bool = True):
        """Initialize privacy protector.
        
        Args:
            deid_enabled: Whether to enable de-identification.
        """
        self.deid_enabled = deid_enabled
        
        if deid_enabled:
            try:
                self.analyzer = AnalyzerEngine()
                self.anonymizer = AnonymizerEngine()
            except Exception as e:
                print(f"Warning: Could not initialize Presidio. Using basic de-identification. Error: {e}")
                self.analyzer = None
                self.anonymizer = None
    
    def detect_phi(self, text: str) -> List[Dict[str, Any]]:
        """Detect personally identifiable information in text.
        
        Args:
            text: Input text to analyze.
            
        Returns:
            List of detected PHI entities.
        """
        if not self.deid_enabled or self.analyzer is None:
            return self._basic_phi_detection(text)
        
        try:
            results = self.analyzer.analyze(text=text, language='en')
            return [
                {
                    'entity_type': result.entity_type,
                    'start': result.start,
                    'end': result.end,
                    'score': result.score,
                    'text': text[result.start:result.end]
                }
                for result in results
            ]
        except Exception as e:
            print(f"Error in PHI detection: {e}")
            return self._basic_phi_detection(text)
    
    def _basic_phi_detection(self, text: str) -> List[Dict[str, Any]]:
        """Basic PHI detection using regex patterns.
        
        Args:
            text: Input text to analyze.
            
        Returns:
            List of detected PHI entities.
        """
        patterns = {
            'PHONE': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            'EMAIL': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'SSN': r'\b\d{3}-\d{2}-\d{4}\b',
            'DATE': r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
            'NAME': r'\b[A-Z][a-z]+ [A-Z][a-z]+\b'
        }
        
        entities = []
        for entity_type, pattern in patterns.items():
            for match in re.finditer(pattern, text):
                entities.append({
                    'entity_type': entity_type,
                    'start': match.start(),
                    'end': match.end(),
                    'score': 0.8,
                    'text': match.group()
                })
        
        return entities
    
    def anonymize_text(self, text: str) -> str:
        """Anonymize text by replacing PHI with placeholders.
        
        Args:
            text: Input text to anonymize.
            
        Returns:
            Anonymized text.
        """
        if not self.deid_enabled:
            return text
        
        if self.anonymizer is not None:
            try:
                results = self.analyzer.analyze(text=text, language='en')
                anonymized = self.anonymizer.anonymize(text=text, analyzer_results=results)
                return anonymized.text
            except Exception as e:
                print(f"Error in anonymization: {e}")
                return self._basic_anonymization(text)
        else:
            return self._basic_anonymization(text)
    
    def _basic_anonymization(self, text: str) -> str:
        """Basic anonymization using regex replacement.
        
        Args:
            text: Input text to anonymize.
            
        Returns:
            Anonymized text.
        """
        replacements = {
            r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b': '[PHONE]',
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b': '[EMAIL]',
            r'\b\d{3}-\d{2}-\d{4}\b': '[SSN]',
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b': '[DATE]',
            r'\b[A-Z][a-z]+ [A-Z][a-z]+\b': '[NAME]'
        }
        
        anonymized_text = text
        for pattern, replacement in replacements.items():
            anonymized_text = re.sub(pattern, replacement, anonymized_text)
        
        return anonymized_text
    
    def is_safe_for_logging(self, text: str) -> bool:
        """Check if text is safe for logging (no PHI detected).
        
        Args:
            text: Text to check.
            
        Returns:
            True if safe for logging, False otherwise.
        """
        phi_entities = self.detect_phi(text)
        return len(phi_entities) == 0
    
    def sanitize_for_logging(self, text: str) -> str:
        """Sanitize text for logging by removing PHI.
        
        Args:
            text: Text to sanitize.
            
        Returns:
            Sanitized text safe for logging.
        """
        return self.anonymize_text(text)


def create_safe_log_message(text: str, privacy_protector: PrivacyProtector) -> str:
    """Create a safe log message by removing PHI.
    
    Args:
        text: Original text.
        privacy_protector: Privacy protector instance.
        
    Returns:
        Safe log message.
    """
    if privacy_protector.is_safe_for_logging(text):
        return text
    else:
        return f"[REDACTED] {privacy_protector.sanitize_for_logging(text)}"


def validate_privacy_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate privacy-related configuration settings.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Validated configuration with privacy settings.
    """
    privacy_config = config.get('privacy', {})
    
    # Set defaults
    defaults = {
        'deid_enabled': True,
        'log_phi': False,
        'anonymize_responses': True,
        'phi_detection_threshold': 0.5
    }
    
    for key, default_value in defaults.items():
        if key not in privacy_config:
            privacy_config[key] = default_value
    
    config['privacy'] = privacy_config
    return config
