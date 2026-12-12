
from flask import Flask, render_template, request, jsonify
import os
import uuid
import subprocess
import cv2
import speech_recognition as sr
import librosa

app = Flask(__name__, template_folder="templates")

# Allow large video uploads
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Extract audio from video
def extract_audio(video_path, audio_path):
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            audio_path
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    if result.returncode != 0:
        raise RuntimeError("Audio extraction failed")


# Analyze video for eye contact and posture
def process_video(video_path):

    face = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    eye = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_eye.xml"
    )

    upper = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_upperbody.xml"
    )

    cap = cv2.VideoCapture(video_path)

    eye_t = 0
    post_t = 0
    frames = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face.detectMultiScale(
            gray, 1.3, 5
        )

        eyes = eye.detectMultiScale(gray)

        uppers = upper.detectMultiScale(gray)

        if len(eyes) >= 2:
            eye_t += 1

        if len(faces) > 0 and len(uppers) > 0:
            post_t += 1

        frames += 1

    cap.release()

    eye_score = (
        eye_t / frames
    ) * 100 if frames else 0

    posture_score = (
        post_t / frames
    ) * 100 if frames else 0

    visual = (
        eye_score + posture_score
    ) / 2

    return (
        round(eye_score, 2),
        round(posture_score, 2),
        round(visual, 2)
    )


# Analyze speech from audio
def process_audio(audio_path):

    r = sr.Recognizer()

    try:

        with sr.AudioFile(audio_path) as src:
            audio = r.record(src)

        text = r.recognize_google(audio)

        duration = librosa.get_duration(
            path=audio_path
        )

        if duration <= 0:
            return 0

        wpm = (
            len(text.split()) / duration
        ) * 60

        return round(
            min(wpm / 150, 1) * 100,
            2
        )

    except Exception as e:

        print("Speech analysis error:", e)

        return 0


# Home page
@app.route("/")
def index():

    return render_template("video.html")


# Results page
@app.route("/result")
def result():

    return render_template("results.html")


# Upload and analyze video
@app.route("/upload", methods=["POST"])
def upload():

    if "file" not in request.files:

        return jsonify(
            success=False,
            error="File not received"
        ), 400

    file = request.files["file"]

    if not file.filename:

        return jsonify(
            success=False,
            error="No video selected"
        ), 400

    uid = str(uuid.uuid4())

    raw = os.path.join(
        UPLOAD_FOLDER,
        f"{uid}.webm"
    )

    mp4 = os.path.join(
        UPLOAD_FOLDER,
        f"{uid}.mp4"
    )

    wav = os.path.join(
        UPLOAD_FOLDER,
        f"{uid}.wav"
    )

    try:

        # Save uploaded video
        file.save(raw)

        # Convert WebM to MP4
        conversion = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", raw,
                mp4
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        if conversion.returncode != 0:
            raise RuntimeError("Video conversion failed")

        # Extract audio
        extract_audio(mp4, wav)

        # Analyze video
        eye, posture, visual = process_video(mp4)

        # Analyze speech
        speech = process_audio(wav)

        # Calculate final score
        final = round(
            (visual + speech) / 2,
            2
        )

        result_data = {

            "eye_score": eye,

            "posture_score": posture,

            "visual_score": visual,

            "speech_score": speech,

            "final_score": final,

            "feedback": {

                "eye": (
                    "Good eye contact"
                    if eye >= 50
                    else "Improve eye contact"
                ),

                "posture": (
                    "Good posture"
                    if posture >= 50
                    else "Sit straight"
                ),

                "speech": (
                    "Confident speech"
                    if speech >= 50
                    else "Speak clearly"
                )
            }
        }

        return jsonify(
            success=True,
            result=result_data
        )

    except Exception as e:

        print("Video processing error:", e)

        return jsonify(
            success=False,
            error="Video processing failed. Please try again."
        ), 500

    finally:

        # Clean up temporary files
        for path in [raw, mp4, wav]:

            if os.path.exists(path):

                try:
                    os.remove(path)

                except OSError:
                    pass


# Application entry point
if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001)),
        debug=False
    )
