# ♻️ Smart Waste Classifier

A **Smart Waste Classifier** web application that uses **Deep Learning** (MobileNetV2) to identify different types of waste in real-time. Built with **Flask** and **TensorFlow**, it features a **mobile-friendly interface** where you can use your camera to instantly capture and categorize waste items (e.g., Plastic, Metal context, Glass, etc.).

---

## ✨ Features

* **Real-Time Webcam Classification:** Point your camera and get instant predictions.
* **Mobile-Friendly UI:** Designed for ease of use on smartphones with a clean, simple layout.
* **High Accuracy:** Powered by a Transfer Learning model (MobileNetV2) with >90% accuracy.
* **No Setup Required:** Works directly in the browser.

---

## 🛠️ Technology Stack

* **Backend:** Python, Flask, TensorFlow (Keras), OpenCV
* **Frontend:** HTML5, CSS3, JavaScript
* **Deployment:** Ready for Render (Web Service)

---

## 🚀 Quick Start (Local)

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/manisharyal2001/Waste-Classifier
    cd Smart-Waste-Classifier
    ```

2.  **Install Dependencies:**
    ```bash
    python -m venv venv
    # Windows:
    venv\Scripts\activate
    # Mac/Linux:
    # source venv/bin/activate
    
    pip install -r requirements.txt
    ```

3.  **Run the App:**
    ```bash
    python app.py
    ```
    Access the app at `http://127.0.0.1:5000/`.

---

## 🌍 Deployment on Render

This project is configured for easy deployment on **Render**:

1.  **Push to GitHub:** Commit your code and push to a new valid repository.
2.  **Create Web Service:** Go to [Render Dashboard](https://dashboard.render.com/) -> New -> Web Service.
3.  **Connect Repo:** Select your GitHub repository.
4.  **Settings:**
    * **Runtime:** Python 3
    * **Build Command:** `pip install -r requirements.txt`
    * **Start Command:** `gunicorn app:app`
5.  **Deploy:** Click "Create Web Service". Render will build the app and give you a live URL.

