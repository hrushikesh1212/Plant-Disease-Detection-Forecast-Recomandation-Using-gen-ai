# modules/vision/gemini_client.py
"""
Gemini 2.5 Client for Leaf Disease Validation

Uses Google's Generative AI SDK to validate and refine leaf disease diagnoses.
It acts as a second opinion to the local ONNX model but its output is treated
as the authoritative result in the UI when active.
"""

import os
import json
import logging
import google.generativeai as genai
from typing import Dict, Any, Optional

# Configure logging
logger = logging.getLogger(__name__)

def _get_api_key() -> Optional[str]:
    """Retrieve API key from environment or config."""
    from modules.core.config import get_settings
    settings = get_settings()
    return settings.gemini_api_key

def validate_prediction(image_bytes: bytes, onnx_label: str) -> Dict[str, Any]:
    """
    Send image and local prediction to Gemini for validation.

    Args:
        image_bytes: Raw image data.
        onnx_label: The label predicted by the local ONNX model.

    Returns:
        Dict containing:
        - label: The final diagnosed label (from Gemini).
        - confidence: Confidence score (0.0 - 1.0).
        - reasoning: Brief explanation of the diagnosis.
        - match: Boolean indicating if Gemini agreed with ONNX (informational).
        - error: Error message if something went wrong.
    """
    api_key = _get_api_key()
    if not api_key:
        # Provide a visible error/warning in the UI return so we know why it skipped
        return {"error": "Missing API Key", "label": onnx_label, "confidence": 0.0, "skipped": True, "reasoning": "API Key missing."}

    try:
        genai.configure(api_key=api_key)
        # User requested Gemini 2.5 Flash ONLY.
        model = genai.GenerativeModel('gemini-2.5-flash')

        prompt = f"""
        You are an expert plant pathologist. Analyze this image of a crop leaf.
        
        The local AI model predicted: "{onnx_label}".
        
        1. VALIDATE: Is this a plant leaf? If not, return "unknown|unknown".
        2. IDENTIFY: Diagnose the specific crop and disease/condition.
        3. COMPARE: Does your diagnosis match the local prediction "{onnx_label}"?
        4. OUTPUT: Return a JSON object ONLY, with no markdown formatting.
        
        Format:
        {{
            "is_leaf": true/false,
            "predicted_label": "crop|disease_name",
            "confidence": 0.95,
            "reasoning": "Short explanation of visual symptoms observed.",
            "match": true/false
        }}
        
        Use the standard format "crop|disease" (e.g., "tomato|late_blight", "corn|healthy").
        If the image is not a leaf or unclear, set "predicted_label" to "unknown|unknown".
        """

        response = model.generate_content([
            {'mime_type': 'image/jpeg', 'data': image_bytes},
            prompt
        ])

        # Clean response text (remove markdown code blocks if present)
        text = response.text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.endswith("```"):
            text = text[:-3]
        
        data = json.loads(text.strip())
        
        # Normalize fields for the app
        return {
            "label": data.get("predicted_label", onnx_label),
            "confidence": float(data.get("confidence", 0.0)),
            "reasoning": data.get("reasoning", "No reasoning provided."),
            "match": data.get("match", False),
            "skipped": False
        }

    except Exception as e:
        logger.error(f"Gemini validation failed: {e}")
        return {
            "error": str(e),
            "label": onnx_label, # Fallback to ONNX if Gemini fails
            "confidence": 0.0,   # Low confidence on fallback to indicate issue? Or keep original?
                                 # We'll return 0.0 to maybe trigger "uncertain" logic if desired, 
                                 # or the caller can handle the fallback logic.
            "skipped": True
        }
