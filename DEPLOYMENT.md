# DigitalOcean App Platform Deployment Guide

This repository is configured to deploy on DigitalOcean App Platform with autoscaling support.

## Configuration Files

- **`.do/app.yaml`** - DigitalOcean App Platform configuration (used by DigitalOcean)
- **`render.yaml`** - Render.com configuration (ignored by DigitalOcean)
- **`Dockerfile`** - Docker configuration for building the container

## Deployment Steps

1. **Connect Repository to DigitalOcean:**
   - Go to DigitalOcean App Platform
   - Click "Create App" → "GitHub"
   - Select repository: `Manavkools/modular-microservice-hrffse`
   - DigitalOcean will automatically detect `.do/app.yaml` and use it

2. **Required Environment Variables:**
   Add these in DigitalOcean App Platform → Settings → Environment Variables:
   ```
   LIVEKIT_URL=<your-livekit-server-url>
   LIVEKIT_API_KEY=<your-api-key>
   LIVEKIT_API_SECRET=<your-api-secret>
   AWS_ACCESS_KEY_ID=<your-aws-key>
   AWS_SECRET_ACCESS_KEY=<your-aws-secret>
   AWS_DEFAULT_REGION=ap-south-1
   SMALLEST_API_KEY=<your-smallest-api-key>
   SPEECHIFY_API_KEY=<your-speechify-key>  # Optional
   PORT=8081  # Already set in app.yaml, but can override
   ```

3. **Autoscaling:**
   - Configured in `.do/app.yaml`
   - Min instances: 1
   - Max instances: 10
   - Scales based on CPU usage (70% threshold)

4. **Health Check:**
   - Endpoint: `http://<your-app-url>/health`
   - Returns: `{"status": "healthy", "service": "livekit-agent"}`
   - Runs automatically on port 8081

## Troubleshooting

- **No build logs:** Ensure `.do/app.yaml` exists and is committed to the repository
- **Deployment stuck:** Check that all required environment variables are set
- **Health check failing:** 
  - Verify the app is listening on port 8081 (check logs)
  - Health check endpoint: `http://<your-app-url>/health` or `http://<your-app-url>/`
  - Initial delay is set to 60 seconds to allow agent startup
- **Build fails on download-files:** This is normal - the command is optional and will be skipped if not available
- **Secret detection errors:** Ensure no API keys are hardcoded in shell scripts or config files

## Notes

- The `render.yaml` file is for Render.com deployments and is ignored by DigitalOcean
- The health check server runs in a background thread and doesn't interfere with the LiveKit agent
- Recordings are automatically uploaded to S3, so the app is stateless and safe for autoscaling

