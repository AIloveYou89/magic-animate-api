#!/usr/bin/env python3
"""
MagicAnimate Inference Wrapper
Simplified interface for API usage
"""
import argparse
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

import torch
import numpy as np
from PIL import Image
from omegaconf import OmegaConf
from diffusers import AutoencoderKL, DDIMScheduler
import imageio

# Add MagicAnimate to path
MAGIC_ANIMATE_PATH = Path(__file__).parent / "MagicAnimate"
sys.path.insert(0, str(MAGIC_ANIMATE_PATH))

try:
    from magicanimate.models.unet_controlnet import UNet3DConditionModel
    from magicanimate.models.controlnet import ControlNetModel
    from magicanimate.models.appearance_encoder import AppearanceEncoderModel
    from magicanimate.pipelines.pipeline_animation import AnimationPipeline
    from magicanimate.utils.util import save_videos_grid
except ImportError as e:
    print(f"Error importing MagicAnimate modules: {e}")
    print("Make sure MagicAnimate is cloned in the same directory")
    sys.exit(1)


class MagicAnimateInference:
    """MagicAnimate inference wrapper"""
    
    def __init__(
        self,
        config_path: str = "configs/prompts/animation.yaml",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16
    ):
        self.device = device
        self.dtype = dtype
        self.config = OmegaConf.load(config_path)
        
        print(f"Loading models on {device} with {dtype}...")
        self.pipeline = self._load_pipeline()
        print("Models loaded successfully!")
    
    def _load_pipeline(self) -> AnimationPipeline:
        """Load MagicAnimate pipeline"""
        
        # Load configs
        inference_config = OmegaConf.load(self.config.inference_config)
        
        # Initialize models
        vae = AutoencoderKL.from_pretrained(
            self.config.pretrained_vae_path,
            subfolder="sd-vae-ft-mse"
        ).to(self.device, dtype=self.dtype)
        
        unet = UNet3DConditionModel.from_pretrained_2d(
            self.config.pretrained_base_model_path,
            subfolder="unet",
            unet_additional_kwargs=OmegaConf.to_container(inference_config.unet_additional_kwargs)
        ).to(self.device, dtype=self.dtype)
        
        appearance_encoder = AppearanceEncoderModel.from_pretrained(
            self.config.appearance_encoder_path,
            subfolder="appearance_encoder"
        ).to(self.device, dtype=self.dtype)
        
        controlnet = ControlNetModel.from_pretrained(
            self.config.pretrained_controlnet_path
        ).to(self.device, dtype=self.dtype)
        
        # Load pretrained weights
        if os.path.exists(self.config.magic_adapter_path):
            print(f"Loading Magic Adapter from {self.config.magic_adapter_path}")
            magic_adapter_state_dict = torch.load(
                self.config.magic_adapter_path, 
                map_location=self.device
            )
            unet.load_state_dict(magic_adapter_state_dict, strict=False)
        
        # Initialize scheduler
        noise_scheduler = DDIMScheduler(**OmegaConf.to_container(inference_config.noise_scheduler_kwargs))
        
        # Create pipeline
        pipeline = AnimationPipeline(
            vae=vae,
            unet=unet,
            controlnet=controlnet,
            appearance_encoder=appearance_encoder,
            scheduler=noise_scheduler
        ).to(self.device)
        
        return pipeline
    
    def preprocess_image(self, image_path: str, target_size: tuple = (512, 768)) -> Image.Image:
        """Preprocess source image"""
        img = Image.open(image_path).convert('RGB')
        
        # Resize maintaining aspect ratio
        img.thumbnail(target_size, Image.LANCZOS)
        
        # Center crop to exact size
        width, height = img.size
        target_w, target_h = target_size
        
        left = (width - target_w) // 2
        top = (height - target_h) // 2
        right = left + target_w
        bottom = top + target_h
        
        img = img.crop((left, top, right, bottom))
        
        return img
    
    def preprocess_video(self, video_path: str, max_frames: int = 16) -> np.ndarray:
        """Preprocess driving video"""
        video_reader = imageio.get_reader(video_path)
        fps = video_reader.get_meta_data()['fps']
        
        frames = []
        for i, frame in enumerate(video_reader):
            if i >= max_frames:
                break
            frames.append(frame)
        
        video_reader.close()
        
        # Convert to numpy array
        video = np.stack(frames)
        
        return video
    
    @torch.no_grad()
    def generate(
        self,
        source_image_path: str,
        driving_video_path: str,
        output_path: str,
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        seed: int = 42,
        fps: int = 8,
        max_frames: int = 16
    ) -> str:
        """
        Generate animated video
        
        Args:
            source_image_path: Path to source image (person to animate)
            driving_video_path: Path to driving video (motion reference)
            output_path: Path to save output video
            num_inference_steps: Number of denoising steps (15-40)
            guidance_scale: Classifier-free guidance scale (5-15)
            seed: Random seed for reproducibility
            fps: Output video FPS
            max_frames: Maximum number of frames to process
        
        Returns:
            Path to output video
        """
        
        print(f"\n{'='*50}")
        print(f"Starting inference...")
        print(f"Source: {source_image_path}")
        print(f"Driving: {driving_video_path}")
        print(f"Steps: {num_inference_steps}, Guidance: {guidance_scale}")
        print(f"{'='*50}\n")
        
        # Set seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Preprocess inputs
        print("Preprocessing source image...")
        source_image = self.preprocess_image(source_image_path)
        
        print("Preprocessing driving video...")
        driving_video = self.preprocess_video(driving_video_path, max_frames)
        
        # Run inference
        print(f"Running inference with {num_inference_steps} steps...")
        start_time = datetime.now()
        
        sample = self.pipeline(
            source_image=source_image,
            video=driving_video,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=source_image.width,
            height=source_image.height,
        )
        
        inference_time = (datetime.now() - start_time).total_seconds()
        print(f"Inference completed in {inference_time:.2f}s")
        
        # Save output
        print(f"Saving video to {output_path}...")
        save_videos_grid(sample, output_path, fps=fps)
        
        print(f"\n✓ Video saved successfully!")
        print(f"Output: {output_path}")
        print(f"Duration: {len(driving_video)/fps:.2f}s @ {fps}fps")
        
        return output_path


def main():
    parser = argparse.ArgumentParser(description="MagicAnimate Inference")
    parser.add_argument("--source_image", required=True, help="Path to source image")
    parser.add_argument("--driving_video", required=True, help="Path to driving video")
    parser.add_argument("--output", required=True, help="Path to output video")
    parser.add_argument("--config", default="configs/prompts/animation.yaml", help="Config file")
    parser.add_argument("--num_inference_steps", type=int, default=25, help="Number of inference steps")
    parser.add_argument("--guidance_scale", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--fps", type=int, default=8, help="Output FPS")
    parser.add_argument("--max_frames", type=int, default=16, help="Max frames to process")
    parser.add_argument("--device", default="cuda", help="Device to use")
    
    args = parser.parse_args()
    
    # Check CUDA availability
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        args.device = "cpu"
    
    # Initialize inference
    inferencer = MagicAnimateInference(
        config_path=args.config,
        device=args.device
    )
    
    # Generate video
    inferencer.generate(
        source_image_path=args.source_image,
        driving_video_path=args.driving_video,
        output_path=args.output,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        fps=args.fps,
        max_frames=args.max_frames
    )


if __name__ == "__main__":
    main()
