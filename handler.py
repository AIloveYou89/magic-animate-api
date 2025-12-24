"""
RunPod Serverless Handler for MagicAnimate
"""
import runpod
import torch
import os
import sys
from pathlib import Path
import requests
from PIL import Image
import imageio
import tempfile
import base64
from io import BytesIO

# Add MagicAnimate to path
sys.path.insert(0, "./MagicAnimate")

from inference import MagicAnimateInference

# Initialize model globally (cold start only once)
print("Loading MagicAnimate model...")
inferencer = MagicAnimateInference(device="cuda")
print("Model loaded!")


def download_file(url: str, filepath: str):
    """Download file from URL"""
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()
    
    with open(filepath, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)


def encode_video_to_base64(video_path: str) -> str:
    """Encode video to base64 string"""
    with open(video_path, 'rb') as f:
        video_bytes = f.read()
    return base64.b64encode(video_bytes).decode('utf-8')


def handler(event):
    """
    RunPod handler function
    
    Expected input:
    {
        "input": {
            "source_image_url": "https://...",
            "driving_video_url": "https://...",
            "steps": 25,
            "guidance_scale": 7.5,
            "seed": 42,
            "fps": 8,
            "return_base64": false  # Set true to return video as base64
        }
    }
    """
    try:
        # Get input parameters
        input_data = event.get("input", {})
        
        source_image_url = input_data.get("source_image_url")
        driving_video_url = input_data.get("driving_video_url")
        steps = input_data.get("steps", 25)
        guidance_scale = input_data.get("guidance_scale", 7.5)
        seed = input_data.get("seed", 42)
        fps = input_data.get("fps", 8)
        return_base64 = input_data.get("return_base64", False)
        
        if not source_image_url or not driving_video_url:
            return {
                "error": "Missing source_image_url or driving_video_url"
            }
        
        # Create temp directory
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            # Download inputs
            print("Downloading source image...")
            source_path = tmpdir / "source.jpg"
            download_file(source_image_url, str(source_path))
            
            print("Downloading driving video...")
            driving_path = tmpdir / "driving.mp4"
            download_file(driving_video_url, str(driving_path))
            
            # Run inference
            print("Running inference...")
            output_path = tmpdir / "output.mp4"
            
            inferencer.generate(
                source_image_path=str(source_path),
                driving_video_path=str(driving_path),
                output_path=str(output_path),
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                fps=fps
            )
            
            # Return result
            if return_base64:
                # Return video as base64
                video_base64 = encode_video_to_base64(str(output_path))
                return {
                    "video_base64": video_base64,
                    "fps": fps,
                    "format": "mp4"
                }
            else:
                # Upload to temporary storage (you need to implement this)
                # For now, return base64
                video_base64 = encode_video_to_base64(str(output_path))
                return {
                    "video_base64": video_base64,
                    "message": "Video generated successfully",
                    "fps": fps
                }
                
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


# Start RunPod serverless handler
if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
