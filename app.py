import os
import uuid
import json
import threading
import subprocess
import shutil
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_file
import cv2
from ultralytics import YOLO
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
OUTPUT_FOLDER = BASE_DIR / "outputs"
MODELS_FOLDER = BASE_DIR / "models"
MODELS_JSON = MODELS_FOLDER / "models.json"

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500 MB

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

jobs: dict[str, dict] = {}


def load_model_registry() -> dict:
    if MODELS_JSON.exists():
        with open(MODELS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def get_available_models() -> list[dict]:
    registry = load_model_registry()
    models = []
    for pt_file in MODELS_FOLDER.glob("*.pt"):
        meta = registry.get(pt_file.name, {})
        models.append({
            "file": pt_file.name,
            "name": meta.get("name", pt_file.stem),
            "description": meta.get("description", ""),
        })
    return models


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def convert_to_h264(src: str, dst: str) -> tuple[bool, str]:
    """Re-encode to H.264/yuv420p. Returns (success, message)."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", src,
             "-c:v", "libx264", "-preset", "fast", "-crf", "22",
             "-pix_fmt", "yuv420p",
             "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
             "-movflags", "+faststart",
             "-an", dst],
            capture_output=True,
            timeout=600,
        )
        if result.returncode != 0:
            return False, result.stderr.decode("utf-8", errors="replace")[-800:]
        if not Path(dst).exists() or Path(dst).stat().st_size == 0:
            return False, "ffmpeg ran but output file is empty"
        return True, "ok"
    except FileNotFoundError:
        return False, "ffmpeg not found in PATH"
    except subprocess.TimeoutExpired:
        return False, "ffmpeg timed out"


def process_video(job_id: str, video_path: str, model_file: str, conf: float, iou: float):
    temp_path = str(OUTPUT_FOLDER / f"{job_id}_raw.mp4")
    final_path = str(OUTPUT_FOLDER / f"{job_id}.mp4")
    try:
        jobs[job_id]["status"] = "loading"
        jobs[job_id]["progress"] = 0

        model_path = MODELS_FOLDER / model_file
        model = YOLO(str(model_path))

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        # Try H.264 codecs directly; fall back to mp4v if none open
        writer = None
        native_h264 = False
        for codec in ("avc1", "H264", "X264"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            w = cv2.VideoWriter(temp_path, fourcc, fps, (width, height))
            if w.isOpened():
                writer = w
                native_h264 = True
                break
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(temp_path, fourcc, fps, (width, height))

        jobs[job_id]["status"] = "processing"
        frame_count = 0

        for result in model(video_path, stream=True, conf=conf, iou=iou):
            frame = result.plot()
            writer.write(frame)
            frame_count += 1
            if total_frames > 0:
                jobs[job_id]["progress"] = min(int(frame_count / total_frames * 92), 92)

        writer.release()

        jobs[job_id]["status"] = "converting"
        jobs[job_id]["progress"] = 95

        if native_h264:
            # Already H.264 — just rename, no ffmpeg needed
            shutil.move(temp_path, final_path)
            jobs[job_id]["ffmpeg_ok"] = True
            jobs[job_id]["ffmpeg_msg"] = f"native codec (no ffmpeg)"
        else:
            ok, msg = convert_to_h264(temp_path, final_path)
            jobs[job_id]["ffmpeg_ok"] = ok
            jobs[job_id]["ffmpeg_msg"] = msg
            if ok:
                os.remove(temp_path)
            else:
                print(f"[vision-lab] ffmpeg failed for job {job_id}: {msg}")
                shutil.move(temp_path, final_path)

        jobs[job_id]["status"] = "done"
        jobs[job_id]["progress"] = 100
        jobs[job_id]["output"] = final_path

    except Exception as e:
        for p in (temp_path, final_path):
            if Path(p).exists():
                try:
                    os.remove(p)
                except OSError:
                    pass
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)


@app.route("/")
def index():
    models = get_available_models()
    return render_template("index.html", models=models)


@app.route("/api/models")
def api_models():
    return jsonify(get_available_models())


@app.route("/api/process", methods=["POST"])
def api_process():
    if "video" not in request.files:
        return jsonify({"error": "No video file"}), 400

    file = request.files["video"]
    model_file = request.form.get("model", "")
    conf = float(request.form.get("conf", 0.4))
    iou = float(request.form.get("iou", 0.45))
    output_name = request.form.get("output_name", "").strip() or "output"

    if not file.filename or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    if not model_file or not (MODELS_FOLDER / model_file).exists():
        return jsonify({"error": "Model not found"}), 400

    job_id = str(uuid.uuid4())
    filename = secure_filename(file.filename)
    video_path = str(UPLOAD_FOLDER / f"{job_id}_{filename}")
    file.save(video_path)

    jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "output": None,
        "error": None,
        "output_name": secure_filename(output_name),
    }

    thread = threading.Thread(
        target=process_video,
        args=(job_id, video_path, model_file, conf, iou),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>")
def api_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify({
        "status": job["status"],
        "progress": job["progress"],
        "error": job.get("error"),
        "ffmpeg_ok": job.get("ffmpeg_ok"),
        "ffmpeg_msg": job.get("ffmpeg_msg"),
    })


@app.route("/api/debug/<job_id>")
def api_debug(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    out = job.get("output")
    return jsonify({
        "job_id": job_id,
        "status": job["status"],
        "ffmpeg_ok": job.get("ffmpeg_ok"),
        "ffmpeg_msg": job.get("ffmpeg_msg"),
        "output_exists": Path(out).exists() if out else False,
        "output_size_kb": round(Path(out).stat().st_size / 1024) if out and Path(out).exists() else None,
        "error": job.get("error"),
    })


@app.route("/api/output/<job_id>")
def api_output(job_id: str):
    job = jobs.get(job_id)
    if not job or job["status"] != "done":
        return jsonify({"error": "Output not ready"}), 404
    return send_file(job["output"], mimetype="video/mp4", conditional=True)


@app.route("/api/download/<job_id>")
def api_download(job_id: str):
    job = jobs.get(job_id)
    if not job or job["status"] != "done":
        return jsonify({"error": "Output not ready"}), 404
    name = request.args.get("name", "").strip()
    name = secure_filename(name) if name else (job.get("output_name") or "output")
    return send_file(job["output"], mimetype="video/mp4", as_attachment=True,
                     download_name=f"{name}.mp4")


if __name__ == "__main__":
    UPLOAD_FOLDER.mkdir(exist_ok=True)
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5000)
