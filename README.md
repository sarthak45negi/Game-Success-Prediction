# 🎮 Game Success Prediction using Machine Learning

Predict the commercial success of a Steam game before release using Machine Learning.

This project analyzes various game attributes such as price, genre, platform support, developer, publisher, supported languages, achievements, and release date to predict whether a game will become a **Hit**, **Average**, or **Flop**.

---

## 🚀 Live Demo

https://your-render-url.onrender.com

---

## 📸 Screenshots

### Home Page

(Add screenshot here)

### Prediction Result

(Add screenshot here)

---

## ✨ Features

- Predicts game success before release
- Three prediction classes:
  - 🏆 Hit
  - ⭐ Average
  - ❌ Flop
- Beautiful responsive UI
- Real-time prediction
- Automated feature engineering
- Frequency Encoding
- MultiLabel Encoding
- Standard Scaling
- XGBoost Classifier

---

## 🧠 Machine Learning Pipeline

Raw Input

↓

Feature Engineering

- Release Year
- Release Month
- Release Day
- Supported Language Count
- Audio Language Count

↓

Frequency Encoding

- Developers
- Publishers

↓

MultiLabel Encoding

- Genres
- Categories

↓

StandardScaler

↓

XGBoost Classifier

↓

Prediction

---

## 📊 Input Features

- Release Date
- Required Age
- Price
- DLC Count
- Windows Support
- macOS Support
- Linux Support
- Achievements
- Supported Languages
- Full Audio Languages
- Developers
- Publishers
- Categories
- Genres

---

## 🛠️ Tech Stack

### Frontend

- HTML
- CSS
- JavaScript

### Backend

- Flask

### Machine Learning

- XGBoost
- Scikit-learn
- Pandas
- NumPy

---

## 📁 Project Structure

```
Game-Success-Prediction/
│
├── app.py
├── artifacts/
├── src/
├── templates/
├── static/
├── requirements.txt
├── Procfile
├── runtime.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Game-Success-Prediction.git
```

Move into the project

```bash
cd Game-Success-Prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open

```
http://127.0.0.1:5000
```

---





