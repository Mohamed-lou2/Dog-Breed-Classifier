# Dog Breed Classifier

A multi-class image classifier that identifies dog breeds from photos, built and compared using two different deep learning approaches: a custom CNN trained from scratch, and transfer learning on top of pretrained ImageNet networks.

**Test accuracy: 90.3%**

## Approaches

### 1. Custom CNN (`Dogs.py`, `Model.py`, `Model.ipynb`)
A convolutional network built from scratch in Keras:
- 3× `Conv2D` + `MaxPooling2D` blocks, followed by dense layers
- Data augmentation via `ImageDataGenerator` (rotation, width/height shift, shear, zoom, horizontal flip) to reduce overfitting on a limited dataset
- Trained end-to-end on labeled breed folders using `flow_from_directory`

### 2. Transfer Learning (`Load.py`, `Load_test.py`, `Train.py`, `Train-2.py`, `predict.py`, `momovgg19.ipynb`)
Feature extraction using pretrained ImageNet backbones (**VGG19**, **NASNetLarge**) with the top classification layer removed, followed by a lightweight dense classifier head trained on the extracted features:
- Backbone weights frozen; only the head (`Dense(256, relu)` → `Dropout(0.5)` → `Dense(softmax)`) is trained
- **Stratified 5-fold cross-validation** to get a more reliable estimate of performance on limited data
- **Early stopping** on validation loss to prevent overfitting
- Full evaluation suite: accuracy, precision, recall, F1-score, and confusion matrix (scikit-learn)
- Model architecture and weights serialized separately (`model_structure.json` + `model_weights.h5`) for portable inference

### Inference
- `Dog-prediction.py` — single-image prediction with `matplotlib` visualization of the predicted breed
- `Dog-cv2.py` — real-time prediction and display using OpenCV

## Dataset
Breed classes follow the Stanford Dogs Dataset convention (ImageNet WordNet IDs, e.g. `n02085620-Chihuahua`, `n02090622-borzoi`), organized into per-breed training/testing folders.

## Results
```
Epoch 150/150
90/90 [==============================] - loss: 0.6666 - accuracy: 0.7803 - val_loss: 0.3063 - val_accuracy: 0.9030
43/43 - loss: 0.3063 - accuracy: 0.9030
Test accuracy: 0.9030
```

## Tech Stack
Python · TensorFlow / Keras · VGG19 · NASNetLarge · scikit-learn · OpenCV · NumPy · joblib

## Repo Structure
```
├── Dogs.py                  # Custom CNN — build + train
├── Model.py / Model.ipynb   # Custom CNN architecture (notebook version)
├── Load.py                  # Feature extraction (train set) via NASNetLarge
├── Load_test.py             # Feature extraction (test set) via NASNetLarge
├── Train.py                 # Classifier head training (single split)
├── Train-2.py                # Classifier head training + stratified k-fold + full metrics
├── predict.py                # Single-image prediction via VGG19 features
├── Dog-prediction.py         # Prediction + matplotlib visualization
├── Dog-cv2.py                 # Real-time prediction via OpenCV
├── CNN-Algorithms.ipynb      # Exploring available pretrained Keras architectures
├── model_structure.json      # Saved model architecture
└── model_weights.h5          # Saved trained weights
```

## Author
**Mohamed Loubachria** — [GitHub](https://github.com/Mohamed-lou2) · [LinkedIn](https://www.linkedin.com/in/mohamed-loubachria-3ab118304)
