# Credit Card Fraud Detection System

![Streamlit App](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-FF6F00?style=for-the-badge&logo=scikit-learn&logoColor=white)

A Streamlit web application for detecting fraudulent credit card transactions using machine learning with the ExtraTreesClassifier algorithm.

## Features

- Real-time fraud probability detection
- Adjustable fraud detection threshold
- Interactive model performance visualization
- Feature importance analysis
- Balanced class handling for imbalanced datasets
- Responsive web interface

![Application Screenshot](./image.png)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/premkumaranubhav/credit-card-fraud-detection.git
cd credit-card-fraud-detection

2. Install dependencies:
pip install -r requirements.txt
Usage:
Place your credit card transaction data in a CSV file named credit card fraud.csv in the project root

Run the Streamlit application: streamlit run Fraud.py
Access the web interface at http://localhost:8501

Configuration
Use the sidebar to adjust settings:

Test Set Size: Control the train-test split ratio (default: 30%)

Fraud Threshold: Adjust sensitivity (0.01-0.99)

Show Raw Data: Toggle display of transaction data

File Structure
credit-card-fraud-detection/
├── Fraud.py               # Main application code
├── credit card fraud.csv  # Transaction dataset
├── requirements.txt       # Python dependencies
└── README.md              # This documentation

Requirements
Python 3.7+
Streamlit
scikit-learn
pandas
numpy
matplotlib

License
MIT License