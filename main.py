from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import shutil
import os

app = FastAPI()

# CORS for frontend (Next.js)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development; restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load your trained YOLO model
model = YOLO("best.pt")  # Ensure best.pt is in the same folder as this file

@app.get("/")
def root():
    return {"message": "Waste Classification API is running!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Save uploaded file temporarily
    file_path = f"temp_{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Predict using YOLO model
    results = model.predict(source=file_path)
    top_class = results[0].names[results[0].probs.top1]

    # Delete temp file after prediction
    if os.path.exists(file_path):
        os.remove(file_path)

    return {"prediction": top_class}
