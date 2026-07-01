import io
import boto3
from PIL import Image
import config


def download_image_from_s3(s3_key: str) -> Image.Image:
    s3 = boto3.client(
        "s3",
        aws_access_key_id=config.AWS_ACCESS_KEY,
        aws_secret_access_key=config.AWS_SECRET_KEY,
        region_name=config.AWS_REGION,
    )
    buf = io.BytesIO()
    s3.download_fileobj(config.AWS_BUCKET, s3_key, buf)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
