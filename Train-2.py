from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten
from keras.callbacks import EarlyStopping
from pathlib import Path
import joblib
import numpy as np
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score 

# Load data set
# define filenames
x = joblib.load('x_train.dat')
y = joblib.load('y_train.dat')
x_test = joblib.load('x_test.dat')
y_test = joblib.load('y_test.dat')

fold = 1
kf = StratifiedKFold(n_splits=5, shuffle=True)
for train, test in kf.split(x,y):

    print(f"Fold #{fold} train={len(train)} test={len(test)}")
    fold += 1

    x_train = x[train]
    y_train = y[train]
    x_valid = x[test]
    y_valid = y[test]

# Create a model and add layers
model = Sequential()
model.add(Flatten(input_shape=x_train.shape[1:]))

# define the number of neuron and activation function
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))

# define the number of output classes and output activation function
model.add(Dense(12, activation='softmax'))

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

y_prediction = model.predict(x_test)
y_prediction = np.argmax (y_prediction, axis = 1)

# Accuracy
print('Accuracy: %.3f' % accuracy_score(y_test, y_prediction))
print('\n')

# Confusion Matrix
cm = confusion_matrix(y_test, y_prediction)
print('\n***** Confusion Matrix *****\n')
print(cm)
print('\n')

# Precision
p = precision_score(y_test, y_prediction, average = 'micro')
print('Precision: ', round(p,2))

# Recall
r = recall_score(y_test, y_prediction, average = 'micro')
print('Recall: ', round(r,2))

# F1-score
f1 = f1_score(y_test, y_prediction, average = 'micro')
print('F1 Score: ', round(f1,2))

# Save neural network structure
model_structure = model.to_json()

# define json filename
f = Path('model_structure.json')
f.write_text(model_structure)

# Save neural network's trained weights

# define h5 filename
model.save_weights("model_weights.h5")


