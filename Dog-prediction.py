import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt


# Load the saved model
model = tf.keras.models.load_model('dog_breed_classifier.h5')

# Load the new image
img = image.load_img('borzoi.jpg', target_size=(450, 450))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = x / 255.0

# Pass the image through the model
preds = model.predict(x)

# Get the predicted breed
breed_names = ["n02085620-Chihuahua", "n02085782-Japanese_spaniel", "n02085936-Maltese_dog", 
               "n02086240-Shih-Tzu", "n02086646-Blenheim_spaniel", "n02086910-papillon", 
               "n02087394-Rhodesian_ridgeback","n02088094-Afghan_hound", "n02088238-basset", "n02088364-beagle", 
               "n02088466-bloodhound", "n02088632-bluetick", "n02089078-black-and-tan_coonhound", 
               "n02090622-borzoi", "n02090721-Irish_wolfhound"]
breed_index = np.argmax(preds)
breed_name = breed_names[breed_index]

# Show the image with the predicted breed as the title
plt.imshow(img)
plt.title(f'Predicted breed: {breed_name}')
plt.show()

# Print the predicted breed and the probabilities for all breeds
print('Probabilities:', preds)
print('Predicted breed:', breed_name)