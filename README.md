# recognition-service

FastAPI service for face detection and embedding using InsightFace.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in AWS credentials
uvicorn main:app --reload --port 8000
```

First startup downloads the `buffalo_l` model (~300 MB) automatically from the InsightFace model zoo.

## Endpoints

- `GET /health` — liveness check
- `POST /recognize` — detect faces in an S3 image and match/create face tags

## Environment variables

| Variable | Description |
|---|---|
| `AWS_ACCESS_KEY` | AWS access key ID |
| `AWS_SECRET_KEY` | AWS secret access key |
| `AWS_BUCKET` | S3 bucket name |
| `AWS_REGION` | AWS region (e.g. `us-east-1`) |
| `SPRING_BOOT_CALLBACK_URL` | Base URL of the Spring Boot service (default `http://localhost:8080`) |
