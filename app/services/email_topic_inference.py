from typing import Dict, Any
from app.models.similarity_model import EmailClassifierModel
from app.features.factory import FeatureGeneratorFactory
from app.dataclasses import Email

class EmailTopicInferenceService:
    """Service that orchestrates email topic classification using feature similarity matching"""
    
    def __init__(self):
        self.model = EmailClassifierModel()
        self.feature_factory = FeatureGeneratorFactory()
    
    def classify_email(self, email: Email, use_similarity_search: bool = False) -> Dict[str, Any]:
        """
        Classify an email into topics.
        Requirement: Optionally use either topic classification or 
        select the class of the most similar stored email.
        """
        # Step 1: Generate features from email (the "Factory" part)
        features = self.feature_factory.generate_all_features(email)
        
        # Step 2: Choose classification strategy based on the flag
        if use_similarity_search:
            # NEW: Uses the email-to-email similarity logic we added to the model
            predicted_topic = self.model.predict_by_email_similarity(features)
        else:
            # STANDARD: Uses the topic description similarity logic
            predicted_topic = self.model.predict(features)
            
        # Get scores for all topics to show the "confidence" levels
        topic_scores = self.model.get_topic_scores(features)
        
        return {
            "predicted_topic": predicted_topic,
            "topic_scores": topic_scores,
            "features": features,
            "available_topics": self.model.topics,
            "method_used": "email_similarity" if use_similarity_search else "topic_description"
        }
    
    # --- NEW: Required for the "Demonstrate" part of the assignment ---
    def reload_model_data(self):
        """
        Force the model to reload JSON files.
        Call this after adding a new topic or email via the API.
        """
        self.model.reload_data()

    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get information about the inference pipeline"""
        return {
            "available_topics": self.model.topics,
            "topics_with_descriptions": self.model.get_all_topics_with_descriptions()
        }