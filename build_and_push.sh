#!/bin/bash

# Build and push Docker image to Docker Hub for RunPod

# Configuration
DOCKER_USERNAME="your-dockerhub-username"  # THAY ĐỔI NÀY
IMAGE_NAME="magic-animate-api"
TAG="latest"

FULL_IMAGE_NAME="${DOCKER_USERNAME}/${IMAGE_NAME}:${TAG}"

echo "Building Docker image: ${FULL_IMAGE_NAME}"
docker build -f Dockerfile.runpod -t ${FULL_IMAGE_NAME} .

echo "Pushing to Docker Hub..."
docker push ${FULL_IMAGE_NAME}

echo "✓ Done!"
echo ""
echo "RunPod Docker Image: ${FULL_IMAGE_NAME}"
echo ""
echo "Next steps:"
echo "1. Go to RunPod Serverless dashboard"
echo "2. Create new template with this image"
echo "3. Deploy endpoint"
