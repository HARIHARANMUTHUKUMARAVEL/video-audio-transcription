from flask import Flask, request, jsonify
import whisper
import subprocess
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load Whisper model once
model = whisper.load_model("medium")  # use "base" if laptop is slow

@app.route("/")
def home():
    return "Audio & Video to Text API (Whisper Full Lyrics)"

@app.route("/speech-to-text", methods=["POST"])
def speech_to_text():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    uploaded_file = request.files["file"]
    input_path = os.path.join(UPLOAD_FOLDER, uploaded_file.filename)
    uploaded_file.save(input_path)

    audio_path = os.path.join(UPLOAD_FOLDER, "audio.wav")

    # Extract audio from video/audio
    subprocess.run([
        "ffmpeg", "-y",
        "-i", input_path,
        "-ar", "16000",
        "-ac", "1",
        audio_path
    ], check=True)

    # FULL transcription with Whisper
    result = model.transcribe(audio_path)

    return jsonify({
        "status": "success",
        "text": result["text"]
    })


if __name__ == "__main__":
    app.run(debug=True)
