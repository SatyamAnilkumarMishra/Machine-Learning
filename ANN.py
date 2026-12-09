# Artificial Neural Network (ANN) on MNIST Dataset

# Step 1: Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical

# Step 2: Load dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Step 3: Normalize data
X_train = X_train / 255.0
X_test = X_test / 255.0

# Step 4: One-hot encode labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Step 5: Build ANN model
model = Sequential()

model.add(Flatten(input_shape=(28, 28)))  # Flatten 28x28 to 784
model.add(Dense(128, activation='relu'))  # Hidden layer
model.add(Dense(10, activation='softmax'))  # Output layer for 10 classes

# Step 6: Compile and train the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1
)

# Step 7: Evaluate on test set
loss, accuracy = model.evaluate(X_test, y_test)

print(f'Test Accuracy: {accuracy:.4f}')

# Step 8: Predict and visualize
predictions = model.predict(X_test)

plt.imshow(X_test[0], cmap='gray')
plt.title(f'Predicted Label: {np.argmax(predictions[0])}')
plt.axis('off')
plt.show()
