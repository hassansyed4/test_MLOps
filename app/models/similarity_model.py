import os
import json
import numpy as np
from typing import Dict, Any, List
from sentence_transformers import SentenceTransformer

class EmailClassifierModel:
    """Email classifier model using embedding similarity"""

    def __init__(self):
        # Load the model once during initialization
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        # Initial data load
        self.reload_data()

    # --- NEW: Helper to refresh the model when new topics/emails are added ---
    def reload_data(self):
        """Reload topics and pre-compute embeddings"""
        self.topic_data = self._load_topic_data()
        self.topics = list(self.topic_data.keys())
        self.topic_embeddings = self._compute_topic_embeddings()
        # Load stored emails for similarity search
        self.stored_emails = self._load_stored_emails()

    def _load_topic_data(self) -> Dict[str, Dict[str, Any]]:
        """Load topic data from data/topic_keywords.json"""
        data_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data', 'topic_keywords.json')
        with open(data_file, 'r') as f:
            return json.load(f)

    # --- NEW: Helper to load the emails.json file ---
    def _load_stored_emails(self) -> List[Dict[str, Any]]:
        """Load emails from data/emails.json"""
        data_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data', 'emails.json')
        if os.path.exists(data_file):
            with open(data_file, 'r') as f:
                return json.load(f)
        return []

    def _compute_topic_embeddings(self) -> Dict[str, np.ndarray]:
        """Pre-compute embeddings for all topic descriptions"""
        topic_embeddings = {}
        for topic, data in self.topic_data.items():
            description = data['description']
            embedding = self.model.encode(description, convert_to_numpy=True)
            topic_embeddings[topic] = embedding
        return topic_embeddings

    # --- NEW: Predict by finding the closest match in emails.json ---
    def predict_by_email_similarity(self, features: Dict[str, Any]) -> str:
        """Classify by finding the most similar stored email (Ground Truth)"""
        email_embedding = features.get("email_embeddings_average_embedding", None)
        if not email_embedding or not self.stored_emails:
            return "Unknown"

        best_topic = "Unknown"
        highest_similarity = -1.0

        for stored in self.stored_emails:
            # Generate embedding for the stored email body
            stored_text = f"{stored['subject']} {stored['body']}"
            stored_embedding = self.model.encode(stored_text, convert_to_numpy=True)
            
            # Calculate similarity
            sim = self._calculate_cosine_similarity(np.array(email_embedding), stored_embedding)
            
            if sim > highest_similarity:
                highest_similarity = sim
                # Return the ground truth of the most similar email
                best_topic = stored.get("ground_truth", "Unknown")

        return best_topic

    def predict(self, features: Dict[str, Any]) -> str:
        """Classify email into one of the topics using topic description similarity"""
        scores = self.get_topic_scores(features)
        return max(scores, key=scores.get)

    def get_topic_scores(self, features: Dict[str, Any]) -> Dict[str, float]:
        """Get classification scores for all topics"""
        scores = {}
        for topic in self.topics:
            score = self._calculate_topic_score(features, topic)
            scores[topic] = float(score)
        return scores

    # --- NEW: Refactored math into a reusable helper ---
    def _calculate_cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        dot_product = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)

    def _calculate_topic_score(self, features: Dict[str, Any], topic: str) -> float:
        """Calculate cosine similarity between email and topic embeddings"""
        email_embedding = features.get("email_embeddings_average_embedding", None)
        if email_embedding is None:
            return 0.0

        if isinstance(email_embedding, list):
            email_embedding = np.array(email_embedding)

        topic_embedding = self.topic_embeddings[topic]
        cosine_similarity = self._calculate_cosine_similarity(email_embedding, topic_embedding)
        
        # Normalize to 0-1 range
        return float((cosine_similarity + 1) / 2)

    def get_topic_description(self, topic: str) -> str:
        return self.topic_data[topic]['description']

    def get_all_topics_with_descriptions(self) -> Dict[str, str]:
        return {topic: self.get_topic_description(topic) for topic in self.topics}