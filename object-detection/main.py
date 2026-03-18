from fastapi import FastAPI

app = FastAPI(title="Object Detection API")

@app.get("/")
def read_root():
    return {"message": "Object Detection is running perfectly in Docker!"}

@app.get("/health")
def health_check():
    return {"status": "ok", "gpu_ready": False} # Tạm thời để False, sau này có GPU đổi sau