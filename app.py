
from flask import Flask, render_template, request, jsonify
import os
import uuid
import subprocess
import logging
import wave
import cv2
import speech_recognition as sr

app = Flask(__name__, template_folder="templates")

app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_ffmpeg(command, step):
    logger.info("Starting FFmpeg: %s", step)

    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120
        )

        if result.returncode != 0:
            logger.error(
                "FFmpeg failed at %s: %s",
                step,
                result.stderr[-3000:]
            )
            raise RuntimeError(f"FFmpeg failed during {step}")

        logger.info("FFmpeg completed: %s", step)

    except subprocess.TimeoutExpired:
        logger.error("FFmpeg timeout: %s", step)
        raise RuntimeError(f"FFmpeg timed out during {step}")


def extract_audio(video_path, audio_path):
    run_ffmpeg(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vn", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1", audio_path
        ],
        "audio extraction"
    )

    if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        raise RuntimeError("Audio file was not created")


def process_video(video_path):
    logger.info("Starting video analysis")

    face = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )
    upper = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_upperbody.xml"
    )

    if face.empty() or eye.empty() or upper.empty():
        raise RuntimeError("OpenCV cascade files could not be loaded")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open converted video")

    eye_t = 0
    post_t = 0
    frames = 0
    frame_number = 0

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            if frame_number % 5 != 0:
                continue

            height, width = frame.shape[:2]

            if width > 640:
                new_height = int(height * 640 / width)
                frame = cv2.resize(frame, (640, new_height))

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face.detectMultiScale(gray, 1.3, 5)
            eyes = eye.detectMultiScale(gray)
            uppers = upper.detectMultiScale(gray)

            if len(eyes) >= 2:
                eye_t += 1

            if len(faces) > 0 and len(uppers) > 0:
                post_t += 1

            frames += 1

    finally:
        cap.release()

    if frames == 0:
        raise RuntimeError("No video frames could be processed")

    eye_score = (eye_t / frames) * 100
    posture_score = (post_t / frames) * 100
    visual = (eye_score + posture_score) / 2

    logger.info("Video analysis completed")

    return (
        round(eye_score, 2),
        round(posture_score, 2),
        round(visual, 2)
    )


def process_audio(audio_path):
    logger.info("Starting audio analysis")

    try:
        with wave.open(audio_path, "rb") as audio_file:
            duration = audio_file.getnframes() / audio_file.getframerate()

        if duration <= 0:
            return 0

        recognizer = sr.Recognizer()
        recognizer.operation_timeout = 15

        with sr.AudioFile(audio_path) as source:
            audio = recognizer.record(source)

        text = recognizer.recognize_google(audio)

        words = len(text.split())
        wpm = words / duration * 60
        score = min(wpm / 150, 1) * 100

        logger.info("Audio analysis completed")
        return round(score, 2)

    except Exception as error:
        logger.warning("Audio analysis failed: %s", str(error))
        return 0


@app.route("/")
def index():
    return render_template("video.html")


@app.route("/result")
def result():
    return render_template("results.html")


@app.route("/upload", methods=["POST"])
def upload():
    raw = None
    mp4 = None
    wav = None

    try:
        logger.info("UPLOAD REQUEST RECEIVED")

        if "file" not in request.files:
            return jsonify(success=False, error="File not received"), 400

        file = request.files["file"]

        if not file or not file.filename:
            return jsonify(success=False, error="Please select a video"), 400

        uid = str(uuid.uuid4())

        raw = os.path.join(UPLOAD_FOLDER, uid + ".webm")
        mp4 = os.path.join(UPLOAD_FOLDER, uid + ".mp4")
        wav = os.path.join(UPLOAD_FOLDER, uid + ".wav")

        logger.info("Saving uploaded video")
        file.save(raw)

        if not os.path.exists(raw) or os.path.getsize(raw) == 0:
            raise RuntimeError("Uploaded file is empty")

        logger.info("Uploaded file size: %s bytes", os.path.getsize(raw))

        run_ffmpeg(
            ["ffmpeg", "-y", "-i", raw, mp4],
            "video conversion"
        )

        if not os.path.exists(mp4) or os.path.getsize(mp4) == 0:
            raise RuntimeError("Video conversion did not create an MP4")

        extract_audio(mp4, wav)

        eye, posture, visual = process_video(mp4)
        speech = process_audio(wav)

        final = round((visual + speech) / 2, 2)

        logger.info("All video analysis completed successfully")

        return jsonify(
            success=True,
            result={
                "eye_score": eye,
                "posture_score": posture,
                "visual_score": visual,
                "speech_score": speech,
                "final_score": final,
                "feedback": {
                    "eye": "Good eye contact" if eye >= 50 else "Improve eye contact",
                    "posture": "Good posture" if posture >= 50 else "Sit straight",
                    "speech": "Confident speech" if speech >= 50 else "Speak clearly"
                }
            }
        )

    except Exception as error:
        logger.exception("VIDEO UPLOAD / PROCESSING FAILED")

        return jsonify(
            success=False,
            error=str(error)
        ), 500

    finally:
        for path in [raw, mp4, wav]:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    logger.warning("Could not delete temporary file: %s", path)


@app.errorhandler(413)
def file_too_large(error):
    return jsonify(
        success=False,
        error="Video is too large. Maximum allowed size is 500 MB."
    ), 413


if __name__ == "__main__":
    app.run(debug=True, port=5001)
