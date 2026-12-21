# MagicAnimate API: on-model fashion videos from one product photo

A GPU API that animates a still photo of a model with a motion reference, built for fashion
e-commerce: one product photo becomes a short clip for a product page, a marketplace listing or
a TikTok/Reels ad, with no video shoot.

It wraps [MagicAnimate](https://github.com/magic-research/magic-animate) (Apache 2.0) and ships
two ways to run it: a RunPod serverless worker that scales to zero, and a FastAPI server with a
job queue. An n8n node example shows how to plug it into a product-content workflow.

```
 model photo (URL) ─┐
                    ├──► MagicAnimate on GPU ──► MP4 clip (base64 or download)
 motion reference ──┘     (steps, guidance, seed, fps)
```

MagicAnimate is driven by a DensePose motion sequence. See the upstream repository for how to
make one from an ordinary video.

## Two ways to run

### 1. RunPod serverless (`handler.py`, `Dockerfile.runpod`)

```bash
# set DOCKER_USERNAME in build_and_push.sh first
./build_and_push.sh
```

Create a RunPod serverless template with that image (about 20 GB container disk), then an
endpoint on an RTX 4090 with min workers 0, so you pay only while a job runs. Allow up to
10 minutes per job.

Request:

```bash
curl -X POST https://api.runpod.ai/v2/<ENDPOINT_ID>/run \
  -H "Authorization: Bearer <RUNPOD_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "source_image_url": "https://example.com/model.jpg",
      "driving_video_url": "https://example.com/motion.mp4",
      "steps": 25,
      "guidance_scale": 7.5,
      "seed": 42,
      "fps": 8
    }
  }'
```

Poll `GET /v2/<ENDPOINT_ID>/status/<job-id>`. The finished job returns
`{"video_base64": "...", "fps": 8, "format": "mp4"}`.

### 2. FastAPI server (`app.py`, `Dockerfile`)

```bash
docker build -t magic-animate-api .
docker run --gpus all -p 8000:8000 magic-animate-api
```

| Method | Path | Purpose |
|---|---|---|
| POST | `/animate` | Start a job (same fields as above) and get a `job_id` |
| GET | `/status/{job_id}` | Job state and error, if any |
| GET | `/download/{job_id}` | Download the finished MP4 |
| GET | `/health` | Server status and number of running jobs |

Jobs are kept in memory; use Redis or a database for production.

## Settings

| Field | Default | Effect |
|---|---|---|
| `steps` | 25 | Denoising steps (15 to 40). Fewer is faster, more is cleaner. |
| `guidance_scale` | 7.5 | How closely the output follows the inputs (5 to 15). |
| `seed` | 42 | Same seed and inputs give the same clip. |
| `fps` | 8 | Frame rate of the output clip. |

Up to 16 frames of motion are used per clip, and the source image is resized to 512 x 768.

Rough cost on a RunPod RTX 4090, from early tests: about 20 seconds per clip at 15 steps and
6 fps, about 40 seconds at 25 steps and 8 fps, which is around one US cent per clip or less.

## n8n integration

Call the endpoint from an n8n **HTTP Request** node, for example after a new product is added:

```json
{
  "parameters": {
    "url": "https://api.runpod.ai/v2/<ENDPOINT_ID>/run",
    "method": "POST",
    "authentication": "genericCredentialType",
    "genericAuthType": "httpHeaderAuth",
    "jsonParameters": true,
    "bodyParametersJson": "={{ JSON.stringify({ input: { source_image_url: $json.model_image, driving_video_url: $json.reference_video, steps: 20, guidance_scale: 7.5 } }) }}"
  },
  "name": "RunPod Submit Job",
  "type": "n8n-nodes-base.httpRequest"
}
```

## Troubleshooting

- **CUDA out of memory:** lower `steps` or use a shorter motion reference.
- **Download timeout:** host the inputs on a faster CDN.
- **Soft or blurry output:** raise `steps` to 25 to 30, `guidance_scale` to 7.5 to 8.5, and use a
  sharper, higher-resolution source photo.

## Project layout

```
handler.py          # RunPod serverless entry point
app.py              # FastAPI server with job queue
inference.py        # MagicAnimate wrapper: preprocessing and generation
Dockerfile.runpod   # Image for RunPod serverless
Dockerfile          # Image for the FastAPI server
build_and_push.sh   # Build and push the RunPod image
```

## License

Built on MagicAnimate (Apache 2.0).
