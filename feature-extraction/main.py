from fastapi import FastAPI

app = FastAPI(title="Feature Extraction API")

@app.get("/")
def read_root():
    return {"message": "Feature Extraction is running perfectly in Docker!"}

@app.get("/health")
def health_check():
    return {"status": "ok", "gpu_ready": False} # Tạm thời để False, sau này có GPU đổi sau