🩺 Diabetes Prediction Using Logistic Regression

A Machine Learning project that predicts the diabetes outcome of a patient using Logistic Regression.

📌 Project Overview

This project trains a Logistic Regression classification model using patient health-related features from the diabetes.csv dataset.

The model uses the input features available in the dataset and predicts the value of the Outcome column.

0 → No diabetes

1 → Diabetes

🛠️ Technologies Used

Python

Pandas

Scikit-learn

Logistic Regression

📊 Dataset

The dataset contains 768 records and 8 input features plus the target column.

Input Features

Feature

Description

Pregnancies

Number of pregnancies

Glucose

Glucose measurement

BloodPressure

Blood pressure measurement

SkinThickness

Skin thickness measurement

Insulin

Insulin measurement

BMI

Body Mass Index

DiabetesPedigreeFunction

Diabetes pedigree function value

Age

Patient age

Target

Column

Meaning

Outcome

0 = No diabetes, 1 = Diabetes

🤖 Machine Learning Model

Algorithm: Logistic Regression

The program loads the dataset, separates the input features from the Outcome target, splits the data into training and testing sets, trains the Logistic Regression model, and evaluates it using accuracy.

The project uses an 80/20 train-test split with random_state=42.

⚙️ How It Works

Diabetes Dataset
       ↓
Separate Features and Outcome
       ↓
Train/Test Split
       ↓
Logistic Regression
       ↓
Model Training
       ↓
Prediction
       ↓
Accuracy Evaluation

💻 Installation

Install the required libraries:

pip install pandas scikit-learn

▶️ Run the Program

Make sure diabetes.csv is in the same folder as the Python file.

Then run:

python diabetes.py

If your Python file has a different name, replace diabetes.py with the actual filename.

🧪 Sample Patient Input

The supplied program contains an example patient input:

[2, 120, 70, 20, 80, 25.5, 0.4, 35]

The trained model is used to predict the patient's Outcome.

📈 Model Evaluation

The program calculates model accuracy using:

accuracy_score(y_test, prediction)

The exact accuracy is calculated when the program is executed on the dataset.

📁 Project Structure

Diabetes-Prediction/
│
├── diabetes.py
├── diabetes.csv
└── README.md

⚠️ Important Note

This project is intended for educational and machine-learning demonstration purposes. It should not be used as a medical diagnostic system or as a substitute for professional medical advice.

👨‍💻 Author

Maaz Khan
