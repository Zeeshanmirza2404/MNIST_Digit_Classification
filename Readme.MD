# ✍️ Draw2Digit – Handwritten Digit Recognition

An interactive Machine Learning application that recognizes handwritten digits (0–9) using the MNIST dataset.

Draw a digit directly on the drawing board or upload an image and let the model predict the handwritten number.

## 🚀 Live Application

**Try:** [Draw2Digit](https://draw2digit.streamlit.app/)]

## 📸 Application Preview

<!-- Add your application screenshot below -->

![Draw2Digit Application Preview](Screenshots/app-preview.png)

## ✨ Features

- Draw handwritten digits using an interactive drawing board.
- Upload handwritten digit images.
- Automatic image preprocessing.
- Grayscale conversion and background adjustment.
- Digit cropping, resizing and normalization.
- Real-time digit prediction.
- Responsive interface supporting light and dark themes.

## 🧠 Machine Learning Model

This project uses the MNIST handwritten digit dataset.

- Dataset: MNIST
- Total images: 70,000
- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Classes: 0–9
- Algorithm: SGDClassifier
- Loss function: Log Loss

The model was trained and evaluated using traditional Machine Learning techniques.

## ⚙️ Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras (MNIST dataset loading)
- Pillow
- Streamlit
- Streamlit Drawable Canvas
- Joblib

## 📂 Project Structure

```text
MNIST_Digit_Classification/
│
├── app.py
├── mnist_digit_classifier.pkl
├── requirements.txt
├── README.md
└── Screenshots/
    └── app-preview.png
```

## 💻 Run Locally

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
```

**2. Navigate to the project**

```bash
cd MNIST_Digit_Classification
```

**3. Create and activate a virtual environment**

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the application**

```bash
streamlit run app.py
```

## 🔍 How It Works

1. User draws or uploads a handwritten digit.
2. The image is converted to grayscale.
3. Background is adjusted when necessary.
4. The digit is cropped and resized to 28 × 28 pixels.
5. Pixel values are normalized.
6. The image is flattened into 784 features.
7. The trained SGDClassifier predicts the digit.

## 📌 Project Objective

The objective is to understand image preprocessing, traditional Machine Learning classification and model deployment by building an interactive handwritten digit recognition application.

---

*Built as a practical Machine Learning project using Python and Streamlit.*