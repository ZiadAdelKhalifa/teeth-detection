# Teeth Classification Using Transfer Learning (MobileNetV2)

A **Medical Computer Vision** image classification pipeline built with **TensorFlow / Keras** using **MobileNetV2 Transfer Learning** and real-time data augmentation to classify dental/teeth conditions with **96.98% validation accuracy**.

---

## Pipeline Architecture

```mermaid
flowchart LR
    DATA[(Dental Image Dataset)] --> LOAD[image_dataset_from_directory<br/>Train / Validation Split]
    LOAD --> AUG[On-the-Fly Data Augmentation<br/>Flip, Rotation, Zoom]
    AUG --> BASE[Pretrained MobileNetV2 Backbone<br/>include_top=False, ImageNet Weights]
    BASE --> HEAD[GlobalAveragePooling + Classification Head]
    HEAD --> TRAIN[50 Epochs Training & Learning Curves]
    TRAIN --> RES[96.98% Validation Accuracy / 0.1271 Val Loss]
```

---

## Key Highlights & Results

- **Transfer Learning Backbone**: Leverages `tf.keras.applications.MobileNetV2` pretrained on ImageNet for strong visual feature extraction with fast inference.
- **Data Exploration & Augmentation**: Visualizes class distributions and compares raw vs. augmented training samples before training.
- **Verified Performance (Epoch 50)**:
  - **Validation Accuracy:** `96.98%` (`val_loss: 0.1271`)
  - **Training Accuracy:** `87.68%` (with active training-time augmentation)
- **Diagnostic Curves**: Plots training vs. validation accuracy and loss curves to inspect convergence and generalization.

---

## Tech Stack

- **Deep Learning:** TensorFlow / Keras (`MobileNetV2`, `image_dataset_from_directory`, Keras augmentation layers)
- **Visualization & Scientific Python:** Matplotlib, NumPy

---

## Project Structure

```text
teeth-detection/
├── teeth_detection_pretrained_model.ipynb   # End-to-end EDA, augmentation, MobileNetV2 training & curves
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/ZiadAdelKhalifa/teeth-detection.git
cd teeth-detection
pip install tensorflow matplotlib numpy jupyter
```

Open `teeth_detection_pretrained_model.ipynb` in **Google Colab** (GPU recommended) or **Jupyter Lab**, update the dataset path to your local/Drive dental image directory, and run all cells.
