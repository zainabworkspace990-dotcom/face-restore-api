import os
import io
import sys
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import Response
from PIL import Image

# CodeFormer directory ko path mein add karein
sys.path.append(os.path.abspath("CodeFormer"))

# Yahan apni restoration logic / functions import karein
# e.g., from restore_api import restore_image_function

app = FastAPI(title="Face Restoration Microservice")

@app.get("/")
def read_root():
    return {"message": "CodeFormer Face Restoration API is running!"}

@app.post("/restore")
async def restore_face(
    image: UploadFile = File(...),
    fidelity: float = Form(0.7)
):
    # Image bytes read karein
    input_bytes = await image.read()
    input_img = Image.open(io.BytesIO(input_bytes)).convert("RGB")

    # --- APNA RESTORATION MODEL CALL KAREIN ---
    # Example:
    # restored_img = restore_image_function(input_img, w=fidelity)
    restored_img = input_img  # Replace this line with your actual inference call

    # Return as PNG binary
    buffer = io.BytesIO()
    restored_img.save(buffer, format="PNG")
    
    return Response(content=buffer.getvalue(), media_type="image/png")

if __name__ == "__main__":
    import uvicorn
    # Hugging Face Spaces default port 7860 hoti hai
    uvicorn.run(app, host="0.0.0.0", port=7860)