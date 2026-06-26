
from flask import Response
import pickle
import numpy as np
import cv2
import os
import re
import nltk
from tensorflow.keras.models import load_model
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import requests
from flask import Flask, render_template, request, jsonify
import zipfile
import io
import json
import joblib
from werkzeug.utils import secure_filename
from models.audio_predict import predict_audio


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"

# Create uploads folder if not exists
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
ALLOWED_AUDIO = {"wav", "mp3", "m4a"}

def allowed_audio(filename):
    return "." in filename and \
           filename.rsplit(".", 1)[1].lower() in ALLOWED_AUDIO

# ---------------- LOAD MODELS ----------------
text_model = pickle.load(open("models/text_model.pkl", "rb"))
vectorizer = pickle.load(open("models/tfidf.pkl", "rb"))
image_model = load_model("models\emotion_7class_model.h5")

# Emotion Labels for Image Model (EDIT if needed)
emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Text Labels (EDIT according to your dataset)
text_labels = ["Healthy", "Depressed"]

nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()



# ---------------- TEXT CLEANING ----------------
def clean_text(text):
    text = text.lower()

    # KEEP emotions like ! ? and basic punctuation
    text = re.sub(r"http\S+", "", text)

    # Keep words + ! ?
    text = re.sub(r"[^a-z!?'\s]", "", text)

    words = text.split()

    # DO NOT remove negations
    important_words = {"not", "no", "never"}

    cleaned_words = []
    for w in words:
        if w in important_words or w not in stop_words:
            cleaned_words.append(lemmatizer.lemmatize(w))

    return " ".join(cleaned_words)

# ---------------- TEXT PREDICTION ----------------
def predict_text(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])

    prediction = text_model.predict(vec)[0]
    confidence = np.max(text_model.predict_proba(vec))

    # If your model outputs 0/1
    if isinstance(prediction, (int, np.integer)):
        label = text_labels[prediction]
    else:
        label = prediction

    return label, confidence

# ---------------- IMAGE PREDICTION ----------------
def predict_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (48, 48))
    img = img / 255.0
    img = img.reshape(1, 48, 48, 1)

    pred = image_model.predict(img)
    label_index = np.argmax(pred)
    confidence = np.max(pred)

    label = emotion_labels[label_index]

    return label, confidence

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def generate_frames():
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    

    while True:
        success, frame = camera.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]


            roi = cv2.equalizeHist(roi)

            roi = cv2.resize(roi, (48, 48))
            roi = roi / 255.0
            roi = roi.reshape(1, 48, 48, 1)


            prediction = image_model.predict(roi)
            confidence = np.max(prediction)
            label_index = np.argmax(prediction)

            if confidence < 0.5:
                 label = "Uncertain"
            else:
                 label = emotion_labels[label_index]


            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0,255,0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    camera.release()

# ===============================
# AI GENERATED SUMMARY FUNCTION
# ===============================

def generate_ai_summary(predicted_emotion):
    
    summaries = {
        "Happy": "The analysis indicates a positive emotional state. The individual appears mentally stable and emotionally balanced.",
        
        "Sad": "The facial/textual indicators suggest emotional distress or low mood. Continuous sadness may require attention and emotional support.",
        
        "Angry": "The detected emotion suggests elevated stress or frustration levels. Stress management strategies may be beneficial.",
        
        "Fear": "The analysis indicates signs of anxiety or fear-related emotional response. Relaxation techniques may help.",
        
        "Disgust": "The detected emotion may indicate dissatisfaction or discomfort toward a situation.",
        
        "Surprise": "The emotion suggests heightened emotional sensitivity or sudden reaction.",
        
        "Neutral": "The emotional state appears balanced without strong positive or negative indicators.",
        
        "Normal": 
        "The textual indicators suggest a stable emotional condition. No significant signs of psychological distress are detected.",

        "Anxiety": 
        "The analysis suggests symptoms related to anxiety, including excessive worry, restlessness, or nervous thoughts. Persistent anxiety may affect daily functioning.",

        "Stress": 
        "The system detected signs of psychological stress. Stress may be related to workload, personal issues, or emotional pressure.",

        "Depression": 
        "The analysis indicates possible depressive patterns such as low mood, hopelessness, or emotional withdrawal. Continuous depressive symptoms require attention.",

        "Bipolar": 
        "The textual patterns suggest mood instability that may align with bipolar-related symptoms, including emotional highs and lows.",

        "Personality disorder": 
        "The analysis suggests behavioral or emotional patterns that may be associated with personality-related disturbances affecting social or emotional regulation.",

        "Suicidal": 
        "⚠️ The system detected high-risk language patterns that may indicate suicidal thoughts or self-harm tendencies. Immediate attention is strongly recommended."
    }
    

    recommendations = {
        "Happy": "Maintain healthy habits and social engagement to sustain positive mental health.",
        
        "Sad": "Consider mindfulness exercises, talking to trusted individuals, or engaging in relaxing activities.",
        
        "Angry": "Deep breathing, meditation, or physical activity may help regulate emotional levels.",
        
        "Fear": "Practice grounding techniques and reduce exposure to stressful triggers.",
        
        "Disgust": "Identify the source of discomfort and approach it calmly.",
        
        "Surprise": "Ensure emotional balance and adequate rest.",
        
        "Neutral": "Continue maintaining a stable and balanced lifestyle.",

           "Normal":
        "Maintain a healthy lifestyle, regular sleep schedule, exercise, and positive social interactions to preserve mental well-being.",

        "Anxiety":
        "Practice deep breathing exercises, meditation, structured routines, and limit exposure to stress triggers. Consider professional support if symptoms persist.",

        "Stress":
        "Adopt stress management techniques such as time management, physical activity, relaxation exercises, and proper rest.",

        "Depression":
        "Engage in small daily activities, maintain social connections, and consider speaking with a mental health professional for guidance.",

        "Bipolar":
        "Mood tracking, structured daily routines, and professional psychiatric evaluation are recommended for effective management.",

        "Personality disorder":
        "Long-term therapy and structured psychological support can help improve emotional regulation and interpersonal functioning.",

        "Suicidal":
        "🚨 Immediate professional help is strongly advised. Please contact a mental health professional, trusted individual, or local emergency services immediately."
    }
    

    return summaries.get(predicted_emotion, ""), recommendations.get(predicted_emotion, "")


# ---------------- ROUTES ----------------

# Home Page
@app.route("/")
def home():
    return render_template("home.html")

# Analyze Page (Tabs Page)
@app.route("/analyze")
def analyze():
    return render_template("analyze.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/webcam")
def webcam():
    return render_template("webcam.html")

@app.route("/video")
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')
@app.route("/audio")
def audio():
    return render_template("audio.html")


# Prediction Route
@app.route("/predict", methods=["POST"])
def predict():

    text_result = None
    image_result = None
    final_emotion = None

    # -------- TEXT INPUT --------
    user_text = request.form.get("text")

    if user_text and user_text.strip():
        text_label, text_conf = predict_text(user_text)
        text_result = (text_label, round(text_conf * 100, 2))
        final_emotion = text_label   # store for summary

    # -------- IMAGE INPUT --------
    image_file = request.files.get("image")

    if image_file and image_file.filename != "":
        image_path = os.path.join(app.config["UPLOAD_FOLDER"], image_file.filename)
        image_file.save(image_path)

        img_label, img_conf = predict_image(image_path)
        image_result = (img_label, round(img_conf * 100, 2))
        final_emotion = img_label   # store for summary

    # If nothing predicted
    if final_emotion is None:
        final_emotion = "Neutral"

    summary, recommendation = generate_ai_summary(final_emotion)

    return render_template(
        "result.html",
        text_result=text_result,
        image_result=image_result,
        summary=summary,
        recommendation=recommendation
    )
import requests
# Separate chatbot page
@app.route("/chatbot")
def chatbot():
    return render_template("chatbot.html")

# Chat API (CONNECTED TO OLLAMA)
@app.route("/chat", methods=["POST"])
def chat():

    user_message = request.json.get("message")

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3",   # 🔁 change if using different model
                "prompt": user_message,
                "stream": False
            }
        )

        ollama_reply = response.json()["response"]

        return jsonify({"reply": ollama_reply})

    except Exception as e:
        return jsonify({"reply": "Error connecting to Ollama model."})
    
# ---------------- WHATSAPP PAGE ----------------
def predict_text_proba(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])

    probs = text_model.predict_proba(vec)[0]

    return dict(zip(text_labels, probs))
@app.route("/whatsapp")
def whatsapp():
    return render_template("whatsapp.html")


@app.route("/whatsapp_predict", methods=["POST"])
def whatsapp_predict():

    file = request.files.get("file")
    if not file:
        return "No file uploaded"

    content = file.read().decode("utf-8", errors="ignore")
    messages = content.split("\n")

    class_scores = {label: 0 for label in text_labels}
    valid_msgs = 0

    for msg in messages:

        # -------- CLEAN --------
        if "-" in msg:
            msg = msg.split("-", 1)[-1]

        if ":" in msg:
            msg = msg.split(":", 1)[-1]

        msg = msg.strip().lower()

        if len(msg) < 5:
            continue

        try:
            probs = predict_text_proba(msg)

            # -------- MESSAGE WEIGHT --------
            weight = 1

            if len(msg) > 50:
                weight += 1

            if any(w in msg for w in ["sad","depressed","stress","alone","tired"]):
                weight += 2

            # -------- ADD FULL PROBABILITIES --------
            for label, p in probs.items():

                # Penalize Normal dominance
                if label.lower() in ["normal", "healthy"]:
                    p *= 0.6

                class_scores[label] += p * weight

            valid_msgs += 1

        except:
            continue

    # -------- FINAL DECISION --------
    if valid_msgs > 0:

        # Normalize scores
        total = sum(class_scores.values())
        for k in class_scores:
            class_scores[k] /= total

        final_label = max(class_scores, key=class_scores.get)
        confidence = class_scores[final_label] * 100

        # Prevent fake 100%
        confidence = min(confidence, 90)

    else:
        final_label = "Neutral"
        confidence = 50

    summary, recommendation = generate_ai_summary(final_label)

    return render_template(
        "result.html",
        text_result=(final_label, round(confidence, 2)),
        summary=summary,
        recommendation=recommendation
    )
# ---------------- INSTAGRAM PAGE ----------------
@app.route("/instagram")
def instagram():
    return render_template("instagram.html")
@app.route("/instagram_predict", methods=["POST"])
def instagram_predict():

    import io, zipfile, json
    import numpy as np
    import cv2

    zip_file = request.files.get("zipfile")
    if not zip_file:
        return "No ZIP file uploaded"

    zip_bytes = io.BytesIO(zip_file.read())
    zip_ref = zipfile.ZipFile(zip_bytes, 'r')

    text_results = []
    image_results = []
    found_data = False

    # ==============================
    # PROCESS FILES
    # ==============================
    for file in zip_ref.namelist():

        # =========================================
        # TEXT EXTRACTION (CAPTIONS + CHATS)
        # =========================================
        if file.endswith(".json"):
            try:
                with zip_ref.open(file) as f:
                    data = json.load(f)

                texts = []

                # -------- CASE 1: DICT --------
                if isinstance(data, dict):

                    # Posts (captions)
                    for post in data.get("posts", []):
                        caption = post.get("caption", "")
                        if isinstance(caption, dict):
                            caption = caption.get("text", "")
                        texts.append(str(caption))

                    # Messages (DMs)
                    for msg in data.get("messages", []):
                        text = msg.get("text", "") or msg.get("content", "")
                        texts.append(str(text))

                    # Media fallback
                    for item in data.get("media", []):
                        caption = item.get("caption", "")
                        if isinstance(caption, dict):
                            caption = caption.get("text", "")
                        texts.append(str(caption))

                # -------- CASE 2: LIST --------
                elif isinstance(data, list):
                    for item in data:
                        text = item.get("text", "") or item.get("caption", "")
                        texts.append(str(text))

                # -------- PROCESS TEXT --------
                for text in texts:
                    text = text.strip()

                    if len(text) < 5:
                        continue

                    found_data = True

                    probs = predict_text_proba(text)

                    label = max(probs, key=probs.get)
                    confidence = probs[label]

                    # Neutral filter
                    if confidence < 0.6:
                        label = "Neutral"

                    text_results.append({
                        "label": label,
                        "confidence": float(confidence)
                    })

            except Exception as e:
                print("JSON Error:", e)
                continue

        # =========================================
        # IMAGE PROCESSING
        # =========================================
        elif file.lower().endswith((".jpg", ".jpeg", ".png")):
            try:
                with zip_ref.open(file) as f:
                    file_bytes = np.frombuffer(f.read(), np.uint8)
                    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    continue

                found_data = True

                img = cv2.resize(img, (48, 48))
                img = img / 255.0
                img = img.reshape(1, 48, 48, 1)

                pred = image_model.predict(img)[0]

                idx = np.argmax(pred)
                emotion = emotion_labels[idx]
                confidence = float(pred[idx])

                image_results.append({
                    "emotion": emotion,
                    "confidence": confidence
                })

            except Exception as e:
                print("Image Error:", e)
                continue

    if not found_data:
        return "❌ No usable Instagram data found in ZIP"

    # =========================================
    # TEXT AGGREGATION (UNBIASED)
    # =========================================
    def aggregate_text(results):
        scores = {}

        for r in results:
            if r["label"] == "Neutral":
                continue
            scores.setdefault(r["label"], []).append(r["confidence"])

        return {k: np.mean(v) for k, v in scores.items()} if scores else {}

    text_scores = aggregate_text(text_results)

    if text_scores:
        total = sum(text_scores.values()) + 1e-6
        text_scores = {k: v / total for k, v in text_scores.items()}
        text_label = max(text_scores, key=text_scores.get)
        text_conf = round(text_scores[text_label] * 100, 2)
    else:
        text_label = "No Text Data"
        text_conf = 0

    # =========================================
    # IMAGE AGGREGATION
    # =========================================
    def map_emotion(emotion):
        mapping = {
            "Happy": "Healthy",
            "Neutral": "Healthy",
            "Surprise": "Healthy",
            "Sad": "Depressed",
            "Fear": "Anxiety",
            "Angry": "Stress",
            "Disgust": "Stress"
        }
        return mapping.get(emotion, "Healthy")

    def aggregate_images(results):
        scores = {}

        for r in results:
            label = map_emotion(r["emotion"])
            scores.setdefault(label, []).append(r["confidence"])

        return {k: np.mean(v) for k, v in scores.items()} if scores else {}

    image_scores = aggregate_images(image_results)

    if image_scores:
        total = sum(image_scores.values()) + 1e-6
        image_scores = {k: v / total for k, v in image_scores.items()}
        image_label = max(image_scores, key=image_scores.get)
        image_conf = round(image_scores[image_label] * 100, 2)
    else:
        image_label = "No Image Data"
        image_conf = 0

    # =========================================
    # INSIGHT (IMPORTANT)
    # =========================================
    if text_label in ["Depressed", "Stress", "Anxiety"] and image_label == "Healthy":
        insight = "User may be masking emotions (positive images but negative text)"
    elif text_label == "Healthy" and image_label in ["Depressed", "Stress", "Anxiety"]:
        insight = "Emotional signals detected in images but text appears normal"
    else:
        insight = "Text and image signals are consistent"

    # =========================================
    # FINAL LABEL (TEXT PRIORITY)
    # =========================================
    final_label = text_label if text_label != "No Text Data" else image_label

    # =========================================
    # AI SUMMARY
    # =========================================
    summary, recommendation = generate_ai_summary(final_label)

    # =========================================
    # RETURN (MATCHES YOUR HTML)
    # =========================================
    return render_template(
        "result.html",
        text_result=(text_label, text_conf),
        image_result=(image_label, image_conf),
        prediction=final_label,
        summary=summary,
        recommendation=recommendation,
        insight=insight
    )
@app.route("/whatsapp_android")
def whatsapp_android():
    return render_template("whatsapp_android.html")

@app.route("/whatsapp_ios")
def whatsapp_ios():
    return render_template("whatsapp_ios.html")

@app.route("/whatsapp_windows")
def whatsapp_windows():
    return render_template("whatsapp_windows.html")

@app.route("/whatsapp_linux")
def whatsapp_linux():
    return render_template("whatsapp_linux.html")

   

@app.route("/instagram_android")
def instagram_android():
    return render_template("instagram_android.html")

@app.route("/instagram_ios")
def instagram_ios():
    return render_template("instagram_ios.html")

@app.route("/instagram_windows")
def instagram_windows():
    return render_template("instagram_windows.html")

@app.route("/instagram_linux")
def instagram_linux():
    return render_template("instagram_linux.html")
@app.route("/predict_audio", methods=["POST"])
def predict_audio_route():

    if "audio" not in request.files:
        return render_template(
            "audio_result.html",
            error="Please upload an audio file."
        )

    audio = request.files["audio"]

    if audio.filename == "":
        return render_template(
            "audio_result.html",
            error="No audio selected."
        )

    if not allowed_audio(audio.filename):
        return render_template(
            "audio_result.html",
            error="Only WAV, MP3 and M4A files are supported."
        )

    filename = secure_filename(audio.filename)

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    audio.save(filepath)

    emotion, confidence = predict_audio(filepath)

    # Convert emotion into mental status
    mapping = {
        "happy": "Healthy",
        "neutral": "Healthy",
        "ps": "Healthy",

        "sad": "Depressed",
        "fear": "Anxiety",

        "angry": "Stress",
        "disgust": "Stress"
    }

    mental_status = mapping.get(
        emotion.lower(),
        "Healthy"
    )

    summary, recommendation = generate_ai_summary(
        mental_status
    )

    return render_template(

        "audio_result.html",

        emotion=emotion.title(),

        confidence=round(confidence*100,2),

        mental_status=mental_status,

        summary=summary,

        recommendation=recommendation,

        audio_file=filename

    )
if __name__ == "__main__":
    app.run(debug=True)
