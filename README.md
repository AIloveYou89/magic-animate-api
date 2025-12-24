# MagicAnimate API - RunPod Serverless

Motion transfer API for fashion e-commerce using MagicAnimate.

## 🚀 Quick Start

### 1. Test on Google Colab (FREE)

Upload `setup_colab.ipynb` to Google Colab and run all cells.

### 2. Deploy to RunPod Serverless

#### Step 1: Build Docker Image
```bash
# Edit build_and_push.sh with your Docker Hub username
chmod +x build_and_push.sh
./build_and_push.sh
```

#### Step 2: Create RunPod Template

1. Go to https://runpod.io/console/serverless
2. Click "New Template"
3. Settings:
   - **Docker Image:** `your-username/magic-animate-api:latest`
   - **Docker Command:** (leave empty, using CMD from Dockerfile)
   - **Container Disk:** 20 GB
   - **Volume Disk:** 10 GB (for models)
   - **Env Variables:** (none needed)

#### Step 3: Deploy Endpoint

1. Click "New Endpoint"
2. Select your template
3. Settings:
   - **GPUs:** RTX 4090 (recommended)
   - **Min Workers:** 0 (auto-scale)
   - **Max Workers:** 3
   - **Idle Timeout:** 5 seconds
   - **Execution Timeout:** 600 seconds (10 min)

#### Step 4: Test Endpoint
```bash
curl -X POST https://api.runpod.ai/v2/YOUR_ENDPOINT_ID/run \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "source_image_url": "https://example.com/model.jpg",
      "driving_video_url": "https://example.com/dance.mp4",
      "steps": 25,
      "guidance_scale": 7.5,
      "fps": 8
    }
  }'
```

Response:
```json
{
  "id": "job-id",
  "status": "IN_QUEUE"
}
```

Check status:
```bash
curl https://api.runpod.ai/v2/YOUR_ENDPOINT_ID/status/job-id \
  -H "Authorization: Bearer YOUR_API_KEY"
```

## 💰 Cost Estimation

### Economy Mode (15 steps, 6fps):
- Inference time: ~20s on RTX 4090
- Cost: ~$0.005/video

### Quality Mode (25 steps, 8fps):
- Inference time: ~40s on RTX 4090
- Cost: ~$0.010/video

## 📊 n8n Integration
```json
{
  "nodes": [
    {
      "parameters": {
        "url": "https://api.runpod.ai/v2/YOUR_ENDPOINT_ID/run",
        "authentication": "genericCredentialType",
        "genericAuthType": "httpHeaderAuth",
        "method": "POST",
        "jsonParameters": true,
        "bodyParametersJson": "={{ JSON.stringify({\n  input: {\n    source_image_url: $json.model_image,\n    driving_video_url: $json.reference_video,\n    steps: 20,\n    guidance_scale: 7.5\n  }\n}) }}"
      },
      "name": "RunPod Submit Job",
      "type": "n8n-nodes-base.httpRequest"
    }
  ]
}
```

## 🔧 Troubleshooting

### Issue: "CUDA out of memory"
**Solution:** Reduce `steps` or use smaller video

### Issue: "Download timeout"
**Solution:** Increase timeout or host images on faster CDN

### Issue: "Video quality poor"
**Solution:** 
- Increase `steps` (25-30)
- Increase `guidance_scale` (7.5-8.5)
- Use higher resolution source image

## 📝 License

Based on MagicAnimate (Apache 2.0)
```

---

## FILE 6: `.dockerignore`
```
__pycache__
*.pyc
*.pyo
*.pyd
.git
.gitignore
*.md
tests/
.vscode/
.idea/
*.ipynb
outputs/
```

---

# 📦 TÓM TẮT CẤU TRÚC THƯ MỤC HOÀN CHỈNH
```
magic-animate-api/
├── app.py                    ✅ (đã có)
├── inference.py              ✅ (đã có)
├── requirements.txt          ✅ (đã có)
├── Dockerfile               ✅ (đã có)
├── handler.py               🆕 (CHO RUNPOD)
├── Dockerfile.runpod        🆕 (CHO RUNPOD)
├── build_and_push.sh        🆕 (HELPER SCRIPT)
├── setup_colab.ipynb        🆕 (TEST TRÊN COLAB)
├── README.md                🆕 (HƯỚNG DẪN)
└── .dockerignore            🆕 (DOCKER OPTIMIZATION)
