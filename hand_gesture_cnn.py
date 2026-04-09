import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
from tqdm import tqdm
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# Set seed
tf.random.set_seed(3)

# Dataset path (CHANGE THIS)
DATASET_PATH = '/home/tirtha/Desktop/ml 4/archive(1)/leapGestRecog'

# Image size
IMG_SIZE = 64

# Load data
data = []
labels = []

print("Loading images...")

for user_folder in os.listdir(DATASET_PATH):
    user_path = os.path.join(DATASET_PATH, user_folder)
    
    if not os.path.isdir(user_path):
        continue
    
    for gesture_folder in os.listdir(user_path):
        gesture_path = os.path.join(user_path, gesture_folder)
        
        if not os.path.isdir(gesture_path):
            continue

        for img in tqdm(os.listdir(gesture_path)):
            try:
                img_path = os.path.join(gesture_path, img)
                image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                
                if image is not None:
                    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
                    data.append(image)
                    labels.append(gesture_folder)

            except:
                pass

# Convert to numpy
X = np.array(data)
y = np.array(labels)

print("Data shape:", X.shape)
print("Labels shape:", y.shape)

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# Normalize
X = X / 255.0
X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(np.unique(y)), activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train
history = model.fit(
    X_train, y_train,
    epochs=10,
    validation_split=0.1,
    batch_size=32,
    verbose=2
)

# Evaluate
train_loss, train_acc = model.evaluate(X_train, y_train)
test_loss, test_acc = model.evaluate(X_test, y_test)

print(f"\nTraining Accuracy: {train_acc * 100:.2f}%")
print(f"Testing Accuracy: {test_acc * 100:.2f}%")

# Plot Loss
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'])
plt.show()

# Predictions
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_classes, target_names=le.classes_))

# Confusion Matrix
conf_mat = confusion_matrix(y_test, y_pred_classes)

plt.figure(figsize=(10,6))
sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_,
            yticklabels=le.classes_)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()