from keras.models import model_from_json
from pathlib import Path
from tensorflow.keras.preprocessing import image
import numpy as np
from keras.applications import vgg19

# define json filename
f = Path('model_structure.json') # Load the json file that contains the model's structure
model_structure = f.read_text()
# Recreate the Keras model object from the json data
model = model_from_json(model_structure)

# define h5 filename
model.load_weights('model_weights.h5') # Re-load the model's trained weights

# Load an image file to test, resizing it to 64x64 pixels (as required by this model)

# define filename for testing
img = image.load_img('n02087394_1336.jpg', target_size=(94, 94))

# Convert the image to a numpy array
image_array = image.img_to_array(img)

# Add a forth dimension to the image (since Keras expects a bunch of images, not a single image)
images = np.expand_dims(image_array, axis=0)

# Normalize the data

# define cnn model
images = vgg19.preprocess_input(images)

# Use the pre-trained neural network to extract features from our test image (the same way we did to train the model)

# define cnn model
feature_extraction_model = vgg19.VGG19(weights='imagenet', include_top=False, input_shape=(94, 94, 3))
features = feature_extraction_model.predict(images)

# Given the extracted features, make a final prediction using our own model

# define model prediction
results = model.predict(features)
print('Probability:', results)

predicted_class = np.argmax(results)
print(predicted_class)

# define translate output prediction to class names
predicted_name = 'None'
if predicted_class==0:
    predicted_name = 'n02085620-Chihuahua'
elif predicted_class==1:
    predicted_name = 'n02085782-Japanese_spaniel'
elif predicted_class==2:
    predicted_name = 'n02085936-Maltese_dog'  
elif predicted_class==3:
    predicted_name = 'n02086079-Pekinese'  
elif predicted_class==4:
    predicted_name = 'n02086240-Shih-Tzu'
elif predicted_class==5:
    predicted_name = 'n02086646-Blenheim_spaniel'
elif predicted_class==6:
    predicted_name = 'n02086910-papillon'
elif predicted_class==7:
    predicted_name = 'n02087394-Rhodesian_ridgeback'
elif predicted_class==8:
    predicted_name = 'n02088238-basset'
elif predicted_class==9:
    predicted_name = 'n02088364-beagle'
else:
    predicted_name = 'n02087046-toy_terrier'


print('This is', predicted_name,'with confidence:', results[0][np.argmax(results)]*100)