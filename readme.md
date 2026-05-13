#  Sales Prediction API

##  Overview

This project is a Machine Learning API that predicts sales based on advertising spend across TV, Radio, and Newspaper.

##  Tech Stack

Python, Flask, Scikit-learn, Pandas, NumPy

##  Model

Linear Regression

##  API Endpoint

POST /predict

##  Request (JSON)

{
"TV": 230.1,
"Radio": 37.8,
"Newspaper": 69.2
}

##  Response (JSON)

{
    "prediction": 20.613971470156297
}

##  Run Project

pip install -r requirements.txt
python app.py

##  Note

Make sure `linear_model.pkl` is present in the project folder.

## 👨 Author

Krishna ojha
