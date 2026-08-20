import tensorflow as tf
from tensorflow.keras import layers, models

# Define the input shape of the images
input_shape = (128, 128, 3)

# Define the model architecture
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Load the dataset
train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    'C:/Users/User/DSA-ML/Images/Trainig_Data',
    image_size=(128, 128),
    batch_size=32)

# Train the model
model.fit(train_dataset, epochs=10)