from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten
from keras.callbacks import EarlyStopping
from pathlib import Path
import joblib 

# Load data set
# define filenames
x_train = joblib.load('x_train.dat')
y_train = joblib.load('y_train.dat')
x_test = joblib.load('x_test.dat')
y_test = joblib.load('y_test.dat')

# Create a model and add layers
model = Sequential()
model.add(Flatten(input_shape=x_train.shape[1:]))

# define the number of neuron and activation function
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))

# define the number of output classes and output activation function
model.add(Dense(8, activation='softmax'))

# Compile the model
model.compile(
   # define loss function, optimizer, and metrics
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

callbacks = [EarlyStopping(monitor='val_loss', patience=5)]
# Train the model

# define x train, y train, and epoches
model.fit(
    x_train,
    y_train,
    epochs=1000,
    shuffle=True,
    validation_split= 0.2,
    batch_size= 8,
    callbacks=callbacks
)

eval = model.evaluate(x_test, y_test)
print('\n****** Evaluation ******\n')
print('Loss: ', eval[0])
print('Accuracy: ', eval[1]*100)
print('\n')

# Save neural network structure
model_structure = model.to_json()

# define json filename
f = Path('model_structure.json')
f.write_text(model_structure)

# Save neural network's trained weights

# define h5 filename
model.save_weights("model_weights.h5")


