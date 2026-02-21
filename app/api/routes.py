from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
from app.services.email_topic_inference import EmailTopicInferenceService
from app.dataclasses import Email
from app.features.factory import FeatureGeneratorFactory
import json
import os

router = APIRouter()

# --- Pydantic Models (Data Validation) ---

class EmailRequest(BaseModel):
    subject: str
    body: str
    # NEW: Optional flag to choose the classification method
    use_similarity: bool = False

class TopicAddRequest(BaseModel):
    name: str
    description: str

class EmailClassificationResponse(BaseModel):
    predicted_topic: str
    topic_scores: Dict[str, float]
    features: Dict[str, Any]
    available_topics: List[str]
    method_used: str

# --- Endpoints ---

@router.post("/emails/magicify", response_model=EmailClassificationResponse)
async def classify_email(request: EmailRequest):
    """
    Main inference endpoint.
    Requirement: Update to optionally use topic classification or similarity classification.
    """
    try:
        inference_service = EmailTopicInferenceService()
        email = Email(subject=request.subject, body=request.body)
        
        # We pass the 'use_similarity' flag to the service
        result = inference_service.classify_email(email, use_similarity_search=request.use_similarity)
        
        return EmailClassificationResponse(
            predicted_topic=result["predicted_topic"],
            topic_scores=result["topic_scores"],
            features=result["features"],
            available_topics=result["available_topics"],
            method_used=result["method_used"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/features")
async def get_features():
    """Requirement: GET endpoint that returns info about all feature generators."""
    try:
        factory = FeatureGeneratorFactory()
        generators_info = []
        for name, gen_class in factory._generators.items():
            gen_instance = gen_class()
            # Use dummy email to inspect keys produced by generator
            dummy_email = Email(subject="", body="")
            feature_names = list(gen_instance.generate_features(dummy_email).keys())
            generators_info.append({"name": name, "features": feature_names})
        
        return {"available_generators": generators_info}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/topics/add")
async def add_topic(request: TopicAddRequest):
    """Requirement: Dynamically add new topics and store in the topics file."""
    try:
        data_path = 'data/topic_keywords.json'
        
        # 1. Update the JSON file
        with open(data_path, 'r+') as f:
            data = json.load(f)
            data[request.name] = {"description": request.description, "keywords": []}
            f.seek(0)
            json.dump(data, f, indent=4)
            f.truncate()
        
        # 2. Tell the service to reload the model so it 'sees' the new topic
        inference_service = EmailTopicInferenceService()
        inference_service.reload_model_data()
        
        return {"message": f"Topic '{request.name}' added and model reloaded."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/emails/store")
async def store_email(subject: str, body: str, topic: Optional[str] = None):
    """Requirement: Store emails with an optional ground truth for similarity classifier."""
    try:
        data_path = 'data/emails.json'
        new_entry = {"subject": subject, "body": body, "ground_truth": topic}
        
        # 1. Update or Create emails.json
        if os.path.exists(data_path):
            with open(data_path, 'r+') as f:
                emails = json.load(f)
                emails.append(new_entry)
                f.seek(0)
                json.dump(emails, f, indent=4)
                f.truncate()
        else:
            with open(data_path, 'w') as f:
                json.dump([new_entry], f, indent=4)
        
        # 2. Refresh the model data
        inference_service = EmailTopicInferenceService()
        inference_service.reload_model_data()
            
        return {"message": "Email stored successfully and model reloaded."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/topics")
async def topics():
    inference_service = EmailTopicInferenceService()
    info = inference_service.get_pipeline_info()
    return {"topics": info["available_topics"]}