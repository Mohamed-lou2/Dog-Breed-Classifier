from pathlib import Path
import numpy as np
import joblib
import keras
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from keras.applications import nasnet
# define the classes
classes = ["n02085620-Chihuahua", "n02085782-Japanese_spaniel", "n02085936-Maltese_dog", "n02086079-Pekinese",
           "n02086240-Shih-Tzu", "n02086646-Blenheim_spaniel", "n02086910-papillon", "n02087046-toy_terrier",
           "n02087394-Rhodesian_ridgeback", "n02088238-basset", "n02088364-beagle"]
paths = []
for c in classes:
    # define training data folder
    paths.append(Path("Training_Data") / c)
images = []
labels = []
class_index = 0
for path in paths:
    count_image = 0
    for img in path.glob("*.jpg"):
        img = image.load_img(img,target_size=(126, 126))
        image_array = image.img_to_array(img)
        images.append(image_array)
        labels.append(class_index)
        count_image += 1
    print('The number of ', classes[class_index], count_image)
    class_index += 1

x_train = np.array(images)
y_train = np.array(labels)

# define cnn model
x_train = nasnet.preprocess_input(x_train) # Normalize image data to 0-to-1 range

# define cnn model
pretrained_nn = nasnet.NASNetLarge(weights='imagenet', include_top=False, input_shape=(126, 126, 3))
features_x = pretrained_nn.predict(x_train)

# define output filenames
joblib.dump(features_x, 'x_train.dat')
joblib.dump(y_train, 'y_train.dat')

