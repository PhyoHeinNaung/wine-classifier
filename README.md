# 🍷 Wine Classification Using Neural Network

A Machine Learning web application that predicts wine categories based on their chemical properties using an Artificial Neural Network (ANN). Built with TensorFlow, Scikit-learn, and Streamlit.

## 📌 Project Overview

This project uses a Neural Network to classify wines into three different categories (Class 1, Class 2, and Class 3) based on 13 chemical features.

Users can enter wine measurements through a simple web interface and receive a predicted wine class along with the probability distribution for each class.

## 🚀 Live Demo

**Streamlit App:** https://wine-classifier.streamlit.app/

## 🧠 Model Architecture

The project uses a Feedforward Neural Network with the following architecture:

| Layer | Neurons | Activation |
|---|---:|---|
| Input Layer | 13 | - |
| Hidden Layer 1 | 32 | ReLU |
| Hidden Layer 2 | 16 | ReLU |
| Output Layer | 3 | Softmax |

### Training Configuration

- **Optimizer:** Adam
- **Loss Function:** Sparse Categorical Crossentropy
- **Maximum Epochs:** 200
- **Batch Size:** 16
- **Early Stopping:** Enabled
- **Feature Scaling:** StandardScaler

## 📊 Dataset

**Dataset:** [Wine Recognition Data – Kaggle](https://www.kaggle.com/datasets/amirhosseinzinati/wine-recognition-data)

The dataset contains 178 samples with 13 numerical chemical features and 3 target classes.

### Input Features

1. Alcohol
2. Malic Acid
3. Ash
4. Alcalinity of Ash
5. Magnesium
6. Total Phenols
7. Flavanoids
8. Nonflavanoid Phenols
9. Proanthocyanins
10. Color Intensity
11. Hue
12. OD280/OD315 of Diluted Wines
13. Proline

### Target Classes

- Class 1
- Class 2
- Class 3

## 🛠️ Technologies Used

- Python 3.13
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## 📁 Project Structure

```text
wine-classifier/
│
├── app.py
├── wine_model.keras
├── scaler.pkl
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/PhyoHeinNaung/wine-classifier.git
```

### 2. Navigate to the Project Directory

```bash
cd wine-classifier
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your default browser.

## 🔍 How It Works

1. Users enter 13 chemical measurements of a wine sample.
2. The input data is standardized using the saved StandardScaler.
3. The trained Neural Network processes the standardized features.
4. Softmax activation generates probabilities for the three wine classes.
5. The application displays the predicted class and class probabilities.

## 📈 Model Evaluation

The model is evaluated using:

- Accuracy
- Loss
- Classification Report
- Confusion Matrix
- Training and Validation Graphs

## 🌐 Deployment

The application is deployed using [Streamlit Community Cloud](https://streamlit.io/cloud).

## 🎯 Learning Objectives

This project was developed to gain practical experience in:

- Understanding Artificial Neural Networks
- Building a multi-class classification model
- Data preprocessing and feature scaling
- Model training and evaluation
- Saving and loading trained models
- Integrating a Machine Learning model with Streamlit
- Deploying a Machine Learning application

## 👨‍💻 Author

**Phyo Hein Naung**

Computer Science / Computing Student

---

*This project is created for educational and learning purposes.*
