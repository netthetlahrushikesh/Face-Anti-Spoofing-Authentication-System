import os
import sys
import cv2
import json
from fastapi import FastAPI, Request, Form, Response, HTTPException
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
import uvicorn
import base64
import numpy as np

# Import our custom modules
from inference import InferenceEngine
import database

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="Face Anti-Spoofing Login")

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize the central AI engine
engine = InferenceEngine()

# In-memory session tracking (Simplified for this project)
# In production, use JWT or secure cookies
active_sessions = {}

@app.get("/", response_class=HTMLResponse)
async def login_page(request: Request):
    """Renders the login page with the webcam feed."""
    return templates.TemplateResponse("login.html", {"request": request, "error": None})

@app.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
    """Renders the registration page."""
    return templates.TemplateResponse("register.html", {"request": request, "error": None, "success": None})

@app.post("/register_live", response_class=HTMLResponse)
async def register_live_user(
    request: Request, 
    username: str = Form(...), 
    name: str = Form(...), 
    password: str = Form(...),
    image1: str = Form(...),
    image2: str = Form(...),
    image3: str = Form(...),
    image4: str = Form(...),
    image5: str = Form(...),
):
    """Handles new user registration with live face capture."""
    
    # Check if username exists first
    user_info = database.verify_user(username, "dummy") # We just need to check if user exists, a cleaner check is preferred but this works since create_user handles uniques
    
    success = database.create_user(username, name, password)
    
    if not success:
        return templates.TemplateResponse("register.html", {
            "request": request, 
            "error": "Username already exists. Please choose another.", 
            "success": None
        })

    # Save images to disk for the encoder
    dataset_dir = os.path.join(BASE_DIR, "src", "face_recognition_module", "dataset", username)
    os.makedirs(dataset_dir, exist_ok=True)
    
    images = [image1, image2, image3, image4, image5]
    for i, img_data in enumerate(images):
        # Decode base64
        encoded_data = img_data.split(',')[1]
        nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Save to user folder
        file_path = os.path.join(dataset_dir, f"capture_{i}.jpg")
        cv2.imwrite(file_path, img)
        
    # Trigger encode_faces.py script to append ONLY the new user to the pickle file
    import subprocess
    encoder_path = os.path.join(BASE_DIR, "src", "face_recognition_module", "encode_faces.py")
    
    print(f"[INFO] Encoding facial features for {username}...")
    subprocess.run([sys.executable, encoder_path, "--user", username], check=True)
    
    # Reload the Inference Engine so it picks up the new additions
    global engine
    engine = InferenceEngine()

    # Security & Error Handling: Verify that the AI actually found and saved a face
    if username not in engine.known_names:
        # The webcam photos were too blurry, dark, or didn't contain a face!
        # Roll back the database creation so the user isn't stuck with a ghost account
        import sqlite3
        conn = sqlite3.connect("users.db")
        conn.execute("DELETE FROM users WHERE username = ?", (username,))
        conn.commit()
        conn.close()
        
        return templates.TemplateResponse("register.html", {
            "request": request, 
            "error": "Face not detected clearly in the photos. Please ensure good lighting and try again.", 
            "success": None
        })

    return templates.TemplateResponse("register.html", {
        "request": request, 
        "error": None, 
        "success": "Registration and Face Encoding successful! You can now log in."
    })

@app.post("/login", response_class=HTMLResponse)
async def login_user(request: Request, username: str = Form(...), password: str = Form(...)):
    """
    Step 1 of Login: Verify text credentials. 
    If successful, the frontend will be instructed to trigger Step 2 (Face Verification).
    """
    user_info = database.verify_user(username, password)
    if user_info:
        # Credentials match, but we don't grant full access yet.
        # We render the login page but pass the username to trigger the webcam Face Auth.
        return templates.TemplateResponse("login.html", {
            "request": request, 
            "error": None, 
            "pending_user": username
        })
    else:
        return templates.TemplateResponse("login.html", {
            "request": request, 
            "error": "Invalid username or password.",
            "pending_user": None
        })

@app.post("/verify_face")
async def verify_face(request: Request):
    """
    Step 2 of Login: Receives a webcam frame from the active login session,
    runs the inference engine, and confirms if the face matches the pending username
    AND passes the Liveness check.
    """
    data = await request.json()
    image_data = data.get('image')
    claimed_username = data.get('username')

    if not image_data or not claimed_username:
        raise HTTPException(status_code=400, detail="Missing image or username data.")

    # Decode base64 image from frontend
    encoded_data = image_data.split(',')[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Run the Inference Engine
    processed_frame, results = engine.process_frame(frame)

    if not results:
        return {"status": "failed", "message": "No face detected in the frame. Please look at the camera."}

    # Since there might be multiple faces, we grab the largest one (primary user)
    primary_face = results[0]  
    
    liveness = primary_face.get("liveness", "").lower()
    identity = primary_face.get("identity", "")
    liveness_conf = primary_face.get("liveness_conf", 0.0)
    conf_pct = f"{liveness_conf * 100:.1f}%"
    
    # --- SIMPLE SECURITY LOGIC ---
    
    # Check 1: Is it LIVE or SPOOF?
    if liveness == "spoof":
        return {"status": "failed", "message": f"❌ SPOOF DETECTED ({conf_pct})<br>Access Denied."}
    
    # Check 2: Is this the right person?
    if identity == "Unknown" or identity == "Unknown (No DB)":
        return {"status": "failed", "message": f"✅ LIVE ({conf_pct})<br>❌ Face not recognized. Access Denied."}
        
    if identity.lower() != claimed_username.lower():
        return {"status": "failed", "message": f"✅ LIVE ({conf_pct})<br>❌ Wrong person. Access Denied."}

    # All checks passed!
    session_id = os.urandom(24).hex()
    active_sessions[session_id] = claimed_username
    
    return {
        "status": "success", 
        "message": f"✅ LIVE ({conf_pct})<br>✅ Identity: {identity}",
        "session_id": session_id
    }

@app.get("/home", response_class=HTMLResponse)
async def home_page(request: Request, session_id: str = None):
    """The protected dashboard page."""
    if not session_id or session_id not in active_sessions:
        return RedirectResponse(url="/")
        
    username = active_sessions[session_id]
    return templates.TemplateResponse("home.html", {"request": request, "username": username, "session_id": session_id})

@app.get("/logout")
async def logout(request: Request, session_id: str = None):
    """Logs out the user by destroying the active session."""
    if session_id in active_sessions:
        del active_sessions[session_id]
    return RedirectResponse(url="/")


# --- Optional: Video Streaming Route ---
# Useful if we want to display the bounding boxes live on the frontend
def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        # Run inference
        frame, _ = engine.process_frame(frame)
        
        # Encode as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    print("[INFO] Starting FastAPI Server on http://localhost:8000")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
