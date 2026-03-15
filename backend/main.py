from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router as api_router

app = FastAPI(
    title="FinDeepResearch API",
    description="Enterprise-Grade Financial Deep Research Agent",
    version="1.0.0"
)

# Set up CORS middleware to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api/v1")

@app.get("/")
async def root():
    return {"message": "Welcome to FinDeepResearch API. Use /api/v1/research/task to submit tasks."}

@app.get("/health")
async def health_check():
    return {"status": "ok"}
