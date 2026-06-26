import os
import joblib
import librosa
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D
from tensorflow.keras.layers import Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ===============================================
# Dataset Path
# ===============================================

DATASET_PATH = "archive (14)\TESS Toronto emotional speech set data"

# ===============================================
# Load Dataset
# ===============================================

features = []
labels = []

print("Loading Dataset...")

for folder in os.listdir(DATASET_PATH):

    folder_path = os.path.join(DATASET_PATH, folder)

    if not os.path.isdir(folder_path):
        continue

    emotion = folder.split("_")[-1].lower()

    for file in os.listdir(folder_path):

        if file.endswith(".wav"):

            path = os.path.join(folder_path, file)

            try:

                signal, sr = librosa.load(path, sr=22050)

                mfcc = librosa.feature.mfcc(
                    y=signal,
                    sr=sr,
                    n_mfcc=40
                )

                mfcc = np.mean(mfcc.T, axis=0)

                features.append(mfcc)
                labels.append(emotion)

            except Exception as e:

                print("Skipped :", path)

print("Dataset Loaded")

# ===============================================
# Convert
# ===============================================

X = np.array(features)
y = np.array(labels)

print(X.shape)
print(y.shape)

# ===============================================
# Label Encoding
# ===============================================

encoder = LabelEncoder()

y = encoder.fit_transform(y)

os.makedirs("models", exist_ok=True)

joblib.dump(
    encoder,
    "models/audio_labels.pkl"
)

# ===============================================
# Reshape
# ===============================================

X = X.reshape(
    X.shape[0],
    X.shape[1],
    1
)

# ===============================================
# Split
# ===============================================

x_train, x_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42,

    stratify=y

)

# ===============================================
# CNN Model
# ===============================================

model = Sequential()

model.add(
    Conv1D(
        64,
        kernel_size=3,
        activation="relu",
        input_shape=(40,1)
    )
)

model.add(BatchNormalization())

model.add(MaxPooling1D(pool_size=2))

model.add(Dropout(0.3))

model.add(
    Conv1D(
        128,
        kernel_size=3,
        activation="relu"
    )
)

model.add(BatchNormalization())

model.add(MaxPooling1D(pool_size=2))

model.add(Dropout(0.3))

model.add(Flatten())

model.add(Dense(256, activation="relu"))

model.add(Dropout(0.4))

model.add(Dense(128, activation="relu"))

model.add(Dense(
    len(encoder.classes_),
    activation="softmax"
))

# ===============================================
# Compile
# ===============================================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

# ===============================================
# Callbacks
# ===============================================

checkpoint = ModelCheckpoint(

    "models/audio_model.keras",

    monitor="val_accuracy",

    save_best_only=True,

    mode="max",

    verbose=1

)

early = EarlyStopping(

    monitor="val_loss",

    patience=8,

    restore_best_weights=True

)

# ===============================================
# Train
# ===============================================

history = model.fit(

    x_train,

    y_train,

    validation_data=(

        x_test,

        y_test

    ),

    epochs=40,

    batch_size=32,

    callbacks=[

        checkpoint,

        early

    ]

)

# ===============================================
# Evaluate
# ===============================================

loss, accuracy = model.evaluate(

    x_test,

    y_test

)

print()

print("="*50)

print("Accuracy :", accuracy*100)

print("="*50)

print()

print("Training Completed Successfully")