import os
import sys
import socket
import base64
import subprocess

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import ClientDisconnect

import database
from inference import InferenceEngine


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="LiveAuth v2 - Face Anti-Spoofing Authentication")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

engine = InferenceEngine()
active_sessions = {}

MIN_ENROLL_LIVE_CAPTURES = 4
ENROLL_MIN_REAL_CONF = 0.85
ENROLL_MIN_FACE_AREA_RATIO = 0.08
LOGIN_MIN_REAL_CONF = 0.72
LOGIN_HARD_SPOOF_CONF = 0.93


def reload_engine():
    global engine
    engine = InferenceEngine()


def decode_data_url_image(image_data):
    if not image_data or "," not in image_data:
        raise HTTPException(status_code=400, detail="Invalid image payload.")

    encoded_data = image_data.split(",", 1)[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")
    return frame


def analyze_primary_face(frame):
    analysis_frame = frame.copy()
    _, results = engine.process_frame(analysis_frame)
    if not results:
        return None, None

    primary_face = results[0]
    x, y, w, h = primary_face.get("box", (0, 0, 0, 0))
    face_roi = frame[y:y + h, x:x + w]
    if face_roi.size == 0:
        return primary_face, None
    return primary_face, face_roi


def validate_enrollment_images(image_payloads):
    valid_frames = []
    issues = []

    for capture_index, image_data in enumerate(image_payloads, start=1):
        frame = decode_data_url_image(image_data)
        primary_face, face_roi = analyze_primary_face(frame)

        if not primary_face or face_roi is None:
            issues.append(f"capture {capture_index}: no clear face detected")
            continue

        x, y, w, h = primary_face.get("box", (0, 0, 0, 0))
        face_area_ratio = (w * h) / float(frame.shape[0] * frame.shape[1])
        liveness = str(primary_face.get("liveness", "")).lower()
        liveness_conf = float(primary_face.get("liveness_conf", 0.0))

        if face_area_ratio < ENROLL_MIN_FACE_AREA_RATIO:
            issues.append(f"capture {capture_index}: move closer to the camera")
            continue

        if liveness != "real" or liveness_conf < ENROLL_MIN_REAL_CONF:
            issues.append(f"capture {capture_index}: live face confidence too low ({liveness_conf * 100:.1f}%)")
            continue

        valid_frames.append(frame)

    return valid_frames, issues


@app.get("/", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request, "error": None, "pending_user": None})


@app.get("/login")
async def login_alias():
    return RedirectResponse(url="/")


@app.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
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
    image_payloads = [image1, image2, image3, image4, image5]

    if len(password) < 6:
        return templates.TemplateResponse("register.html", {
            "request": request,
            "error": "Password must be at least 6 characters.",
            "success": None,
        })

    if database.user_exists(username):
        return templates.TemplateResponse("register.html", {
            "request": request,
            "error": "Username already exists. Please choose another.",
            "success": None,
        })

    valid_frames, enrollment_issues = validate_enrollment_images(image_payloads)
    if len(valid_frames) < MIN_ENROLL_LIVE_CAPTURES:
        return templates.TemplateResponse("register.html", {
            "request": request,
            "error": (
                "Enrollment needs at least 4 live captures with your real face. "
                + ("Issues: " + "; ".join(enrollment_issues[:3]) if enrollment_issues else "Please try again in better lighting.")
            ),
            "success": None,
        })

    if not database.create_user(username, name, password):
        return templates.TemplateResponse("register.html", {
            "request": request,
            "error": "Could not create account. Please try again.",
            "success": None,
        })

    dataset_dir = os.path.join(BASE_DIR, "src", "face_recognition_module", "dataset", username)
    os.makedirs(dataset_dir, exist_ok=True)

    try:
        for i, img in enumerate(valid_frames):
            cv2.imwrite(os.path.join(dataset_dir, f"capture_{i}.jpg"), img)

        encoder_path = os.path.join(BASE_DIR, "src", "face_recognition_module", "encode_faces.py")
        print(f"[INFO] Encoding facial features for {username}...")
        subprocess.run([sys.executable, encoder_path, "--user", username], check=True)
        reload_engine()
    except Exception as exc:
        database.delete_user(username)
        if os.path.isdir(dataset_dir):
            for file_name in os.listdir(dataset_dir):
                try:
                    os.remove(os.path.join(dataset_dir, file_name))
                except OSError:
                    pass
            try:
                os.rmdir(dataset_dir)
            except OSError:
                pass
        return templates.TemplateResponse("register.html", {
            "request": request,
            "error": f"Registration failed while processing face data: {exc}",
            "success": None,
        })

    if username not in engine.known_names:
        database.delete_user(username)
        return templates.TemplateResponse("register.html", {
            "request": request,
            "error": "Face not detected clearly in the photos. Please ensure good lighting and try again.",
            "success": None,
        })

    return templates.TemplateResponse("register.html", {
        "request": request,
        "error": None,
        "success": "Registration and face encoding successful. You can now log in.",
    })


@app.post("/login", response_class=HTMLResponse)
async def login_user(request: Request, username: str = Form(...), password: str = Form(...)):
    user_info = database.verify_user(username, password)
    if not user_info:
        return templates.TemplateResponse("login.html", {
            "request": request,
            "error": "Invalid username or password.",
            "pending_user": None,
        })

    return templates.TemplateResponse("login.html", {
        "request": request,
        "error": None,
        "pending_user": username,
    })


@app.post("/verify_face")
async def verify_face(request: Request):
    try:
        data = await request.json()
    except ClientDisconnect:
        print("[WARN] Client disconnected during /verify_face upload.")
        raise HTTPException(status_code=499, detail="Client disconnected.")

    image_data = data.get("image")
    claimed_username = data.get("username")
    if not image_data or not claimed_username:
        raise HTTPException(status_code=400, detail="Missing image or username data.")

    frame = decode_data_url_image(image_data)
    primary_face, face_roi = analyze_primary_face(frame)

    if not primary_face or face_roi is None:
        return {"status": "retry", "message": "No face detected. Hold still and center your face."}

    liveness = primary_face.get("liveness", "").lower()
    liveness_conf = float(primary_face.get("liveness_conf", 0.0))
    conf_pct = f"{liveness_conf * 100:.1f}%"
    claimed_match = False
    claimed_distance = None
    if face_roi.size != 0 and liveness != "spoof":
        claimed_match, claimed_distance = engine.verify_claimed_face(face_roi, claimed_username)

    print(
        f"[VERIFY] user={claimed_username} "
        f"liveness={liveness} conf={liveness_conf:.3f} "
        f"claimed_match={claimed_match} claimed_distance={claimed_distance}"
    )

    if liveness == "spoof" and liveness_conf < LOGIN_HARD_SPOOF_CONF:
        return {"status": "retry", "message": f"Liveness is unstable ({conf_pct}). Hold still and try again."}

    if liveness == "spoof":
        return {"status": "failed", "message": f"Spoof detected ({conf_pct}). Access denied."}

    if liveness_conf < LOGIN_MIN_REAL_CONF:
        return {"status": "retry", "message": f"Live signal is too weak ({conf_pct}). Hold still and try again."}

    if claimed_distance is None:
        return {"status": "retry", "message": f"Live face seen ({conf_pct}), but face matching is still stabilizing."}

    if not claimed_match:
        return {
            "status": "retry",
            "message": f"Live face seen ({conf_pct}), but your stored face match is weak ({claimed_distance:.3f}).",
        }

    session_id = os.urandom(24).hex()
    active_sessions[session_id] = claimed_username
    return {
        "status": "success",
        "message": f"Live face verified ({conf_pct}). Identity: {claimed_username}",
        "session_id": session_id,
    }


@app.get("/home", response_class=HTMLResponse)
async def home_page(request: Request, session_id: str = None):
    if not session_id or session_id not in active_sessions:
        return RedirectResponse(url="/")

    username = active_sessions[session_id]
    return templates.TemplateResponse("home.html", {"request": request, "username": username, "session_id": session_id})


@app.get("/logout")
async def logout(request: Request, session_id: str = None):
    if session_id in active_sessions:
        del active_sessions[session_id]
    return RedirectResponse(url="/")


def generate_frames():
    cap = cv2.VideoCapture(0)
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame, _ = engine.process_frame(frame)
            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            frame_bytes = buffer.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
    finally:
        cap.release()


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    host = "0.0.0.0"
    port = 8000
    try:
        lan_ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        lan_ip = "your-pc-ip"

    print("[INFO] Starting LiveAuth Server")
    print(f"[INFO] Local URL: http://127.0.0.1:{port}")
    print(f"[INFO] Mobile URL: http://{lan_ip}:{port}")
    uvicorn.run(app, host=host, port=port, reload=False)
