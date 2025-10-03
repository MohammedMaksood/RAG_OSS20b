# 🚀 Deployment Guide - Islamic RAG System

## Table of Contents

1. [Local Development Setup](#local-development-setup)
2. [Production Deployment](#production-deployment)
3. [Cloud Deployment Options](#cloud-deployment-options)
4. [Performance Optimization](#performance-optimization)
5. [Monitoring & Maintenance](#monitoring--maintenance)

## Local Development Setup

### Prerequisites

- Python 3.10+
- Ollama with gpt-oss:20b model
- Qdrant Cloud account
- 8GB+ RAM recommended

### Quick Setup

```bash
# 1. Clone repository
git clone <your-repo-url>
cd islamic-rag-system

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env with your credentials

# 5. Start Ollama
ollama serve

# 6. Ingest documents
python scripts/ingest_pdfs.py data/pdfs

# 7. Launch Streamlit UI
streamlit run ui/streamlit_app.py
```

## Production Deployment

### Option 1: Docker Deployment (Recommended)

#### 1. Create Dockerfile

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose port
EXPOSE 8000

# Run FastAPI server
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### 2. Create docker-compose.yml

```yaml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - QDRANT_URL=${QDRANT_URL}
      - QDRANT_API_KEY=${QDRANT_API_KEY}
      - OLLAMA_HOST=http://ollama:11434
      - LANGSMITH_API_KEY=${LANGSMITH_API_KEY}
    depends_on:
      - ollama
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs

  ollama:
    image: ollama/ollama:latest
    ports:
      - "11434:11434"
    volumes:
      - ollama_data:/root/.ollama
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]  # If using GPU

  streamlit:
    build: .
    command: streamlit run ui/streamlit_app.py --server.port 8501
    ports:
      - "8501:8501"
    environment:
      - QDRANT_URL=${QDRANT_URL}
      - QDRANT_API_KEY=${QDRANT_API_KEY}
      - OLLAMA_HOST=http://ollama:11434
    depends_on:
      - api
      - ollama

volumes:
  ollama_data:
```

#### 3. Deploy with Docker

```bash
# Build and start services
docker-compose up -d

# Pull Ollama model (one-time)
docker-compose exec ollama ollama pull gpt-oss:20b

# Check logs
docker-compose logs -f api

# Stop services
docker-compose down
```

### Option 2: Systemd Service (Linux)

#### 1. Create systemd service file

```bash
sudo nano /etc/systemd/system/islamic-rag-api.service
```

```ini
[Unit]
Description=Islamic RAG API Service
After=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/islamic-rag-system
Environment="PATH=/path/to/venv/bin"
EnvironmentFile=/path/to/islamic-rag-system/.env
ExecStart=/path/to/venv/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

#### 2. Enable and start service

```bash
sudo systemctl daemon-reload
sudo systemctl enable islamic-rag-api
sudo systemctl start islamic-rag-api
sudo systemctl status islamic-rag-api
```

### Option 3: Nginx Reverse Proxy

```nginx
# /etc/nginx/sites-available/islamic-rag
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # WebSocket support for streaming
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";

        # Timeouts for long-running requests
        proxy_read_timeout 300s;
        proxy_connect_timeout 75s;
    }
}
```

Enable and restart Nginx:

```bash
sudo ln -s /etc/nginx/sites-available/islamic-rag /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl restart nginx
```

## Cloud Deployment Options

### AWS Deployment

#### Using EC2

1. **Launch EC2 Instance**
   - Instance type: `t3.xlarge` or better (4 vCPU, 16GB RAM)
   - AMI: Ubuntu 22.04 LTS
   - Storage: 100GB SSD

2. **Setup Script**

```bash
#!/bin/bash
# setup-aws.sh

# Update system
sudo apt update && sudo apt upgrade -y

# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sh get-docker.sh

# Install Docker Compose
sudo curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose

# Clone repository
git clone <your-repo-url>
cd islamic-rag-system

# Configure environment
cp .env.example .env
nano .env  # Edit with your credentials

# Deploy
docker-compose up -d
```

3. **Configure Security Group**
   - Allow inbound: 80 (HTTP), 443 (HTTPS), 8000 (API)
   - Restrict source IPs as needed

#### Using ECS (Elastic Container Service)

1. Push Docker image to ECR
2. Create ECS task definition
3. Deploy as ECS service with load balancer
4. Use Secrets Manager for environment variables

### Google Cloud Platform

#### Using Cloud Run

```bash
# Build and push to GCR
gcloud builds submit --tag gcr.io/PROJECT_ID/islamic-rag-api

# Deploy to Cloud Run
gcloud run deploy islamic-rag-api \
  --image gcr.io/PROJECT_ID/islamic-rag-api \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars QDRANT_URL=$QDRANT_URL,QDRANT_API_KEY=$QDRANT_API_KEY
```

### Azure Deployment

#### Using Azure Container Instances

```bash
# Create resource group
az group create --name IslamicRAG --location eastus

# Deploy container
az container create \
  --resource-group IslamicRAG \
  --name islamic-rag-api \
  --image your-registry/islamic-rag:latest \
  --dns-name-label islamic-rag \
  --ports 8000 \
  --environment-variables \
    QDRANT_URL=$QDRANT_URL \
    QDRANT_API_KEY=$QDRANT_API_KEY \
  --cpu 4 --memory 16
```

## Performance Optimization

### 1. Ollama Optimization

```bash
# Use GPU acceleration (if available)
docker run -d --gpus all -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama

# Optimize context window
# In .env:
OLLAMA_CONTEXT_WINDOW=8192  # Balance between speed and context

# Batch processing
EMBEDDING_BATCH_SIZE=64  # Increase if you have more RAM
```

### 2. Qdrant Optimization

```python
# config.yaml
qdrant:
  collection:
    hnsw_config:
      m: 16
      ef_construct: 200
    quantization:
      enabled: true
      type: "scalar"
```

### 3. API Optimization

```python
# Increase workers in production
uvicorn src.api.main:app --workers 8 --host 0.0.0.0 --port 8000

# Enable caching
# Add Redis for session storage
```

### 4. Embedding Cache

```python
# Implement embedding cache
from functools import lru_cache

@lru_cache(maxsize=10000)
def cached_embed(text: str):
    return embed_text(text)
```

## Monitoring & Maintenance

### LangSmith Monitoring

```python
# Enabled via .env
LANGSMITH_TRACING_V2=true
LANGSMITH_API_KEY=your-key

# View traces at https://smith.langchain.com
```

### Health Checks

```bash
# API health check
curl http://localhost:8000/api/v1/health

# Automated monitoring with cron
*/5 * * * * curl -f http://localhost:8000/api/v1/health || systemctl restart islamic-rag-api
```

### Logging

```python
# Configure in config.yaml
logging:
  level: "INFO"
  file: "logs/islamic_rag.log"
  rotation: "10 MB"
  retention: "30 days"
```

### Backup Strategy

```bash
# Backup Qdrant data (export via API)
python scripts/backup_qdrant.py

# Schedule with cron
0 2 * * * /path/to/venv/bin/python /path/to/scripts/backup_qdrant.py
```

### Updates & Maintenance

```bash
# Update dependencies
pip install -r requirements.txt --upgrade

# Update Ollama model
docker-compose exec ollama ollama pull gpt-oss:20b

# Recreate collection (if schema changes)
python scripts/ingest_pdfs.py --recreate

# Rolling restart
docker-compose restart api
```

## Security Best Practices

1. **Environment Variables**
   - Never commit `.env` to version control
   - Use secrets management (AWS Secrets Manager, etc.)

2. **API Authentication**
   ```python
   # Add to FastAPI
   from fastapi.security import HTTPBearer
   security = HTTPBearer()
   ```

3. **Rate Limiting**
   ```python
   from slowapi import Limiter
   limiter = Limiter(key_func=get_remote_address)
   ```

4. **CORS Configuration**
   ```python
   # In .env
   CORS_ORIGINS=["https://your-frontend.com"]
   ```

5. **HTTPS/TLS**
   - Use Let's Encrypt with Certbot
   - Configure Nginx for SSL termination

## Scaling Considerations

### Horizontal Scaling

- **Load Balancer**: Nginx, AWS ALB, or GCP Load Balancer
- **Multiple API Instances**: Scale uvicorn workers
- **Qdrant Replication**: Qdrant Cloud handles this automatically
- **Ollama Scaling**: Deploy multiple Ollama instances behind load balancer

### Vertical Scaling

- Increase CPU/RAM for Ollama inference
- Use GPU instances for faster LLM responses
- Optimize embedding batch sizes

## Troubleshooting Production Issues

### High Memory Usage

```bash
# Monitor memory
docker stats

# Reduce context window
OLLAMA_CONTEXT_WINDOW=4096

# Limit workers
uvicorn src.api.main:app --workers 2
```

### Slow Responses

- Enable re-ranking: `RERANK_ENABLED=true`
- Reduce top_k: `RETRIEVAL_TOP_K=3`
- Check Qdrant latency in dashboard
- Monitor LangSmith traces

### Connection Errors

- Verify Qdrant Cloud cluster is running
- Check firewall rules
- Ensure environment variables are set
- Test with health check endpoint

---

**Production Checklist:**

- [ ] Environment variables configured
- [ ] Qdrant Cloud cluster provisioned
- [ ] Ollama model downloaded
- [ ] Documents ingested
- [ ] Health checks passing
- [ ] LangSmith monitoring enabled
- [ ] Logging configured
- [ ] Backup strategy in place
- [ ] Security hardening complete
- [ ] Load testing performed

For additional support, consult the main README.md or create an issue.
