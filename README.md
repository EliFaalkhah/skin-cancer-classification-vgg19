# Skin Cancer Classification: Malignant vs. Benign

## 1. Project Overview
This project implements a Convolutional Neural Network (CNN) to classify skin lesion images as either **malignant** or **benign**. The model is built using the TensorFlow and Keras frameworks and leverages transfer learning techniques to achieve robust performance. The entire workflow, from data preprocessing and augmentation to model training and evaluation, is documented in the accompanying Jupyter Notebook.

---

## 2. Dataset
This project utilizes the ["Skin Cancer: Malignant vs. Benign"](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign) dataset from Kaggle. The dataset is composed of thousands of JPEG images of skin lesions, pre-categorized into two classes.

The data was split into training and testing sets with the following distribution:

*   **Training Set:**
    *   Benign Images: 1440
    *   Malignant Images: 1197
*   **Testing Set:**
    *   Benign Images: 360
    *   Malignant Images: 300

---

## 3. Model Architecture
The model is a Sequential CNN that uses a pre-trained model as its convolutional base for feature extraction, followed by a custom-built classifier.

The architecture of the custom classifier is as follows:
1.  A `Flatten` layer to convert the feature maps into a single vector.
2.  A `Dense` (fully connected) layer with 512 units and a ReLU activation function.
3.  A `Dropout` layer with a rate of 0.5 to prevent overfitting.
4.  A `Dense` layer with 256 units and a ReLU activation function.
5.  Another `Dropout` layer.
6.  A final `Dense` output layer with 2 units and a `softmax` activation function for multi-class classification (Benign/Malignant).

#### Model Parameters:
*   **Total Parameters:** 33,001,794
*   **Trainable Parameters:** 12,977,410
*   **Non-trainable Parameters:** 20,024,384 (these belong to the frozen layers of the pre-trained base model).

---

## 4. Training Process
The model was compiled and trained with the following configuration:

*   **Optimizer:** `Adam`
*   **Loss Function:** `categorical_crossentropy` (suitable for multi-class classification).
*   **Metrics:** `accuracy` was monitored during training.
*   **Epochs:** The model was trained for 12 epochs.
*   **Data Augmentation:** A `ImageDataGenerator` was used to rescale pixel values from the [0, 255] range to the [0, 1] range.
*   **Callbacks:** The `ReduceLROnPlateau` callback was employed. This callback monitors the validation accuracy and reduces the learning rate if it stops improving, helping the model to find a better minimum for the loss function.

---

## 5. Results
The model's performance was evaluated on the unseen test set after the training was complete.

*   **Final Validation Accuracy (at epoch 12):** ~81.7%
*   **Final Test Loss:** 0.4345
*   **Final Test Accuracy:** **79.69%**

This indicates that the model can correctly classify a previously unseen skin lesion image with approximately 80% accuracy.

---

## 6. Performance Visualization
The training and validation loss curves over the 12 epochs are shown below. This visualization helps in assessing the model's learning progress.
