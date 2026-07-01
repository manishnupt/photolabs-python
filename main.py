from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from routes.recognize import router as recognize_router
from routes.embed import router as embed_router

app = FastAPI()
app.include_router(recognize_router)
app.include_router(embed_router)


@app.get("/health")
def health():
    return {"status": "ok"}
