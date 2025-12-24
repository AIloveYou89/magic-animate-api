# app.py
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, HttpUrl
import requests
import subprocess
import os
import uuid
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="MagicAnimate API")

# Temporary storage
TMP_DIR = Path("/tmp/magic_animate")
TMP_DIR.mkdir(exist_ok=True)

class AnimateRequest(BaseModel):
    source_image_url: HttpUrl
    driving_video_url: HttpUrl
    steps: int = 25  # 15-40, lower = faster but worse
    guidance_scale: float = 7.5  # 5-15
    seed: int = 42
    fps: int = 8  # Output FPS

class AnimateResponse(BaseModel):
    job_id: str
    status: str
    output_video_url: str = None
    error: str = None

# In-memory job storage (for production use Redis)
jobs = {}

def download_file(url: str, filepath: Path):
    """Download file from URL"""
    response = requests.get(str(url), stream=True, timeout=30)
    response.raise_for_status()
    with open(filepath, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    logger.info(f"Downloaded: {filepath}")

def cleanup_files(*filepaths):
    """Remove temporary files"""
    for fp in filepaths:
        if fp and Path(fp).exists():
            os.remove(fp)
            logger.info(f"Cleaned up: {fp}")

def run_inference(job_id: str, source_img: Path, driving_vid: Path, 
                  steps: int, guidance: float, seed: int, fps: int):
    """Run MagicAnimate inference"""
    try:
        output_path = TMP_DIR / f"{job_id}_output.mp4"
        
        # MagicAnimate command
        cmd = [
            "python", "inference.py",
            "--source_image", str(source_img),
            "--driving_video", str(driving_vid),
            "--output", str(output_path),
            "--num_inference_steps", str(steps),
            "--guidance_scale", str(guidance),
            "--seed", str(seed),
            "--fps", str(fps)
        ]
        
        logger.info(f"Running inference for job {job_id}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode != 0:
            raise Exception(f"Inference failed: {result.stderr}")
        
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["output_path"] = str(output_path)
        logger.info(f"Job {job_id} completed")
        
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        logger.error(f"Job {job_id} failed: {e}")
        cleanup_files(source_img, driving_vid)

@app.post("/animate", response_model=AnimateResponse)
async def create_animation(request: AnimateRequest, background_tasks: BackgroundTasks):
    """Create animation job"""
    job_id = str(uuid.uuid4())
    
    # Create temporary files
    source_path = TMP_DIR / f"{job_id}_source.png"
    driving_path = TMP_DIR / f"{job_id}_driving.mp4"
    
    try:
        # Download inputs
        logger.info(f"Job {job_id}: Downloading files...")
        download_file(request.source_image_url, source_path)
        download_file(request.driving_video_url, driving_path)
        
        # Initialize job
        jobs[job_id] = {
            "status": "processing",
            "source": str(source_path),
            "driving": str(driving_path)
        }
        
        # Run inference in background
        background_tasks.add_task(
            run_inference, 
            job_id, source_path, driving_path,
            request.steps, request.guidance_scale, 
            request.seed, request.fps
        )
        
        return AnimateResponse(job_id=job_id, status="processing")
        
    except Exception as e:
        cleanup_files(source_path, driving_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status/{job_id}", response_model=AnimateResponse)
async def get_status(job_id: str):
    """Check job status"""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    response = AnimateResponse(job_id=job_id, status=job["status"])
    
    if job["status"] == "failed":
        response.error = job.get("error")
    
    return response

@app.get("/download/{job_id}")
async def download_video(job_id: str, background_tasks: BackgroundTasks):
    """Download output video and cleanup"""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail=f"Job status: {job['status']}")
    
    output_path = job.get("output_path")
    if not output_path or not Path(output_path).exists():
        raise HTTPException(status_code=404, detail="Output file not found")
    
    # Schedule cleanup after download
    background_tasks.add_task(
        cleanup_files,
        job.get("source"),
        job.get("driving"),
        output_path
    )
    
    from fastapi.responses import FileResponse
    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename=f"animated_{job_id}.mp4"
    )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "active_jobs": len([j for j in jobs.values() if j["status"] == "processing"])}
