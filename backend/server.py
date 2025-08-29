# server.py
import os, shutil, uuid
from typing import Dict, Any, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import pandas as pd

# --- Import InteractiveCellLocationPredictor from codeee.py ---
from codeee import InteractiveCellLocationPredictor

app = FastAPI(title="Cell Location Predictor API")

# CORS setup
origins = ["*"]  # TODO: Restrict to specific domains in production

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = os.path.abspath("./uploads")
OUTPUT_DIR = os.path.abspath("./outputs")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

ALLOWED_MODELS = {"ensemble", "random_forest", "gradient_boost", "ridge"}

def _safe_float(x):
    """Safely convert a value to float, returning None if conversion fails."""
    try:
        return float(x)
    except (ValueError, TypeError):  # Handle TypeError as well
        return None

@app.get("/api/health")
def health():
    return {"ok": True}

@app.post("/api/train")
async def train(
    file: UploadFile = File(...),
    model_type: str = Form("ensemble"),
    output_prefix: str = Form("cell_prediction_results"),
):
    """
    API endpoint to train the cell location prediction model.
    Accepts a CSV file, model type, and output prefix.
    """
    if model_type not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail=f"Invalid model_type. Choose from {sorted(list(ALLOWED_MODELS))}")
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file.")

    uid = uuid.uuid4().hex[:8]  # Generate a unique ID for the uploaded file
    uploaded_path = os.path.join(UPLOAD_DIR, f"{uid}_{file.filename}")  # Construct the full path

    # Save the uploaded file
    with open(uploaded_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        predictor = InteractiveCellLocationPredictor(model_type=model_type)

        # Load data and validate required columns
        if not predictor.load_data(uploaded_path):
            raise HTTPException(status_code=400, detail="Failed to load CSV. Missing required columns?")

        metrics = predictor.train_model()
        csv_files = predictor.export_results_csv(output_prefix)

        files_payload: List[Dict[str, Any]] = []
        if csv_files:
            moved = []
            for p in csv_files:
                src = os.path.abspath(p)
                dst = os.path.join(OUTPUT_DIR, os.path.basename(p))
                try:
                    shutil.move(src, dst)  # Move the file to the output directory
                    moved.append(dst)
                except Exception as e:
                    print(f"Error moving file: {e}")  # Log the error
                    # Consider whether to raise an exception or continue
            for p in moved:
                fname = os.path.basename(p)
                files_payload.append({
                    "label": "Summary CSV" if "summary_" in fname else "Detailed results CSV",
                    "filename": fname,
                    "url": f"/api/files/{fname}",
                })

        metrics = {k: _safe_float(v) for k, v in metrics.items()}  # Safely convert metrics to float

        return JSONResponse({
            "ok": True,
            "model_type": model_type,
            "metrics": metrics,
            "files": files_payload,
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/files/{filename}")
def get_file(filename: str):
    """
    API endpoint to retrieve a file from the output directory.
    """
    path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type="text/csv", filename=filename)

@app.get("/")
async def root():
    return {"message": "Hello World"}

# Optional local run support
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
