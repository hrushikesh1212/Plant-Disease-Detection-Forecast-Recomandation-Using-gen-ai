"""
Script to test Gemini 2.5 Pro integration with a REAL sample image from the local dataset.
Usage: python scripts/test_gemini_real.py
"""
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from modules.vision.gemini_client import validate_prediction
from modules.core.config import get_settings

def main():
    print("Testing Gemini 2.5 Pro Integration with REAL dataset image...")
    
    settings = get_settings()
    if not settings.gemini_api_key:
        print("[ERROR] GEMINI_API_KEY not found in config or env.")
        return

    # Use a known image from the dataset as requested
    # Path: /teamspace/studios/this_studio/agri-assist/.kaggle_dl/potato-tomato-dataset/idata/Image Dataset/test_data/test/tomato_late_822.JPG
    image_path = Path(".kaggle_dl/potato-tomato-dataset/idata/Image Dataset/test_data/test/tomato_late_822.JPG")
    
    # Check if the specific file exists, otherwise search for any jpg in that folder structure
    if not image_path.exists():
        print(f"[WARN] Specific test image not found at {image_path}")
        # Try to find *any* jpg in the .kaggle_dl directory to test with
        base_dir = Path(".kaggle_dl")
        if base_dir.exists():
             found_images = list(base_dir.rglob("*.JPG")) + list(base_dir.rglob("*.jpg"))
             if found_images:
                 image_path = found_images[0]
                 print(f"Found alternative test image: {image_path}")
             else:
                 print("[ERROR] No images found in .kaggle_dl/ to test with.")
                 return
        else:
             print(f"[ERROR] Directory {base_dir} does not exist. Cannot test with local dataset.")
             return

    print(f"Loading image from {image_path}...")
    try:
        image_bytes = image_path.read_bytes()
    except Exception as e:
        print(f"[ERROR] Failed to read image: {e}")
        return

    # We'll claim it's 'tomato|late_blight' since the filename suggests that
    predicted_label = "tomato|late_blight" 
    print(f"Sending image to Gemini (asking to validate '{predicted_label}')...")
    
    result = validate_prediction(image_bytes, predicted_label)
    
    print("\n--- Result ---")
    print(result)
    
    if result.get("skipped"):
        print("\n[WARN] Validation was skipped.")
    elif result.get("match"):
        print("\n[OK] Gemini validated successfully (agreed).")
    else:
        print("\n[OK] Gemini validated successfully (disagreed).")
        print(f"Gemini suggests: {result.get('predicted_label')}")
        print(f"Reason: {result.get('reason')}")

if __name__ == "__main__":
    main()
