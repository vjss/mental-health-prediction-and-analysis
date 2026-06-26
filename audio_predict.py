import os
import librosa
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Current folder (models/)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model
model = load_model(
    os.path.join(BASE_DIR, "models", "audio_model.keras")
)

# Load label encoder
encoder = joblib.load(
    os.path.join(BASE_DIR, "models", "audio_labels.pkl")
)


def predict_audio(audio_path):
    signal, sr = librosa.load(audio_path, sr=22050)

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=40
    )

    mfcc = np.mean(mfcc.T, axis=0)
    mfcc = mfcc.reshape(1, 40, 1)

    prediction = model.predict(mfcc, verbose=0)

    emotion = encoder.inverse_transform(
        [np.argmax(prediction)]
    )[0]

    confidence = float(np.max(prediction))

    return emotion, confidence