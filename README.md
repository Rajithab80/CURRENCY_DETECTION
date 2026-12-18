# Counterfeit Currency Detection Using Machine Learning

## Project Overview

A web-based application that uses Convolutional Neural Networks (CNN) to identify Indian currency images as Genuine or Fake.

## Features

- Upload currency images for verification.
- Predict Genuine or Fake currency.
- Display prediction results.
- Maintain detection history.
- User authentication.

## Technologies Used

- Python 3.9
- TensorFlow
- Keras
- CNN
- OpenCV
- Flask
- HTML
- CSS
- JavaScript
- SQLite
- NumPy
- Pandas

## Project Structure

- `main.py` – Main Flask application.
- `TRAIN.py` – Model training script.
- `currency_classification.h5` – Trained machine learning model.
- `Train/` – Training dataset.
- `Test/` – Testing dataset.
- `templates/` – HTML templates.
- `static/` – Static files.
- `upload/` – Uploaded images.

## How to Run the Project

1. Clone the repository:

   ```bash
   git clone https://github.com/Rajithab80/CURRENCY_DETECTION.git
   ```

2. Open the project folder.

3. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

4. Activate the environment:

   ```bash
   .venv\Scripts\activate
   ```

5. Install dependencies:

   ```bash
   python -m pip install -r req_3_9_0.txt
   ```

6. Run the application:

   ```bash
   python main.py
   ```

7. Open `http://127.0.0.1:5000` in your browser.

## Application Screenshots

### Home Page

![Home Page](screenshots/home.png)

### Currency Upload

![Upload Page](screenshots/upload.png)

### Genuine Currency Prediction

![Genuine Result](screenshots/genuine-result.png)

### Fake Currency Prediction

![Fake Result](screenshots/fake-result.png)

## Author

**Rajitha B.**

- GitHub: https://github.com/Rajithab80
- LinkedIn: https://www.linkedin.com/in/rajithareddyb

## Disclaimer

This project is an academic demonstration. Predictions should not be treated as official currency authentication.
