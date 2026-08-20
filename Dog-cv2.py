import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import cv2

# Load the saved model
model = tf.keras.models.load_model('dog_breed_classifier.h5')

# Load the new image
img_path = 'Blenheim_spaniel.jpg'
img = cv2.imread(img_path, cv2.IMREAD_COLOR)
img = cv2.resize(img, (112, 112))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = x / 255.0

# Pass the image through the model
preds = model.predict(x)

# Get the predicted breed
breed_names = ["n02085620-Chihuahua", "n02085782-Japanese_spaniel", "n02085936-Maltese_dog", 
               "n02086079-Pekinese","n02086240-Shih-Tzu", "n02086646-Blenheim_spaniel", "n02086910-papillon", 
               "n02087046-toy_terrier","n02087394-Rhodesian_ridgeback","n02088094-Afghan_hound", 
               "n02088238-basset", "n02088364-beagle", "n02088466-bloodhound", "n02088632-bluetick", 
               "n02089078-black-and-tan_coonhound", "n02089867-Walker_hound", "n02089973-English_foxhound",
               "n02090379-redbone", "n02090622-borzoi", "n02090721-Irish_wolfhound"]
breed_index = np.argmax(preds)
breed_name = breed_names[breed_index]

# Display the image and the predicted breed
cv2.imshow('Image', img)
cv2.putText(img, breed_name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
cv2.waitKey(0)
cv2.destroyAllWindows()