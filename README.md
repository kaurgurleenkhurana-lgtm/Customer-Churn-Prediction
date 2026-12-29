# ChurnGuard AI – Customer Churn Prediction

A machine learning-based web application that predicts customer churn and helps businesses identify customers who are likely to discontinue their services.

## About the Project

ChurnGuard AI is a customer churn prediction system developed using Python and Machine Learning. It analyzes customer information and predicts the likelihood of a customer leaving a service.

The application provides a user-friendly dashboard where users can enter customer details, generate churn predictions, view risk levels, and access previous prediction reports.

## Key Features

- **User Authentication:** Secure user registration and login.
- **Email OTP Verification:** OTP-based password recovery.
- **Customer Churn Prediction:** Predicts whether a customer is likely to leave.
- **Churn Risk Classification:** Categorizes customers into Low, Medium, and High risk.
- **Prediction Dashboard:** Displays prediction information and customer insights.
- **Prediction History:** Stores and displays previous predictions.
- **Prediction Reports:** View individual customer prediction reports.
- **PDF Reports:** Print or save prediction reports as PDF.
- **Data Validation:** Validates customer information before prediction.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Web Framework | Flask |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Authentication | Flask-Login |
| Security | Flask-WTF, Werkzeug |
| Model Storage | Joblib |

## Machine Learning

The project uses the Telco Customer Churn dataset.

- Dataset: Telco Customer Churn
- Total Records: 7,043
- Target Variable: Churn
- Models evaluated: Decision Tree and Gradient Boosting
- Model selected: Decision Tree Classifier

The selected model was chosen based on its cross-validation F1 score and its ability to identify customers likely to churn.

## Project Structure

```text
Customer_Churn_Prediction/
│
├── app.py
├── config.py
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── cleaned_customer_churn.csv
│
├── models/
│   ├── best_model.pkl
│   └── feature_importance.png
│
├── database/
│
├── templates/
│   ├── index.html
│   ├── signup.html
│   ├── login.html
│   ├── dashboard.html
│   ├── prediction.html
│   ├── history.html
│   └── ...
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── step1.py
├── step2_eda.py
├── step3_cleaning.py
├── step4_model_training.py
└── step5_feature_importance.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kaurgurleenkhurana-lgtm/Customer-Churn-Prediction.git
```

### 2. Open the project folder

```bash
cd Customer-Churn-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a `.env` file in the project root directory.

Add your own secret configuration:

```env
SECRET_KEY=your_secret_key
MAIL_USERNAME=your_email
MAIL_PASSWORD=your_email_app_password
```

Use your own credentials. Never upload your `.env` file to GitHub.

### 7. Run the application

```bash
python app.py
```

### 8. Open in your browser

```text
http://127.0.0.1:5000/
```

## Dataset

The project uses the Telco Customer Churn dataset, which contains customer demographic information, account details, subscribed services, and churn status.

## Project Objective

The main objective is to apply machine learning techniques to customer data to identify potential churn and provide useful insights that can help businesses improve customer retention.

## Future Enhancements

- Deploy the application online.
- Add more machine learning models.
- Improve prediction probability calibration.
- Add advanced analytics and visualizations.
- Enhance customer retention recommendations.

## Author

**Gurleen Kaur**

BCA Student | Aspiring Software Developer | Machine Learning Enthusiast

GitHub: https://github.com/kaurgurleenkhurana-lgtm

---

*Developed as an AI/ML internship project.*