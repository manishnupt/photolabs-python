import os
from dotenv import load_dotenv

load_dotenv()

AWS_ACCESS_KEY = os.environ["AWS_ACCESS_KEY"]
AWS_SECRET_KEY = os.environ["AWS_SECRET_KEY"]
AWS_BUCKET = os.environ["AWS_BUCKET"]
AWS_REGION = os.environ["AWS_REGION"]
