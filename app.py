
import os
import json
import secrets
import hashlib
import hmac
import time
from datetime import datetime
import joblib
import pandas as pd
import requests
from dotenv import load_dotenv

from flask import (
    Flask,
    render_template,
    redirect,
    url_for,
    flash,
    session,
    request
)

from flask_sqlalchemy import SQLAlchemy

from flask_login import (
    LoginManager,
    UserMixin,
    login_user,
    logout_user,
    login_required,
    current_user
)

from flask_wtf import FlaskForm, CSRFProtect

from wtforms import (
    StringField,
    PasswordField,
    SubmitField
)

from wtforms.validators import (
    DataRequired,
    Email,
    Length,
    EqualTo,
    Regexp
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

app = Flask(__name__)


app.config["SECRET_KEY"] = os.environ["SECRET_KEY"]
DATABASE_URL = os.environ.get("DATABASE_URL")

if DATABASE_URL:
    # Support PostgreSQL URLs supplied by hosting providers.
    if DATABASE_URL.startswith("postgres://"):
        DATABASE_URL = DATABASE_URL.replace(
            "postgres://",
            "postgresql://",
            1
        )

    if DATABASE_URL.startswith("postgresql://"):
        DATABASE_URL = DATABASE_URL.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1
        )

    app.config["SQLALCHEMY_DATABASE_URI"] = DATABASE_URL
else:
    app.config["SQLALCHEMY_DATABASE_URI"] = (
        "sqlite:///" +
        os.path.join(app.root_path, "database", "users.db")
    )

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False



# Brevo transactional email settings.
# Set MAIL_DEFAULT_SENDER to the sender address verified in Brevo.
app.config["MAIL_DEFAULT_SENDER"] = os.environ.get(
    "MAIL_DEFAULT_SENDER",
    ""
).strip()

# Session security

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

app.config["SESSION_COOKIE_SECURE"] = (
    os.environ.get("SESSION_COOKIE_SECURE", "False").lower()
    == "true"
)

os.makedirs(
    os.path.join(app.root_path, "database"),
    exist_ok=True
)


# ==========================================
# 2. INITIALIZE FLASK EXTENSIONS
# ==========================================

db = SQLAlchemy(app)

login_manager = LoginManager(app)

csrf = CSRFProtect(app)

login_manager.login_view = "login"

login_manager.login_message = (
    "Please log in to access your account."
)


# ==========================================
# 3. LOAD TRAINED MACHINE LEARNING MODEL
# ==========================================

MODEL_PATH = os.path.join(
    app.root_path,
    "models",
    "best_model.pkl"
)

model = joblib.load(MODEL_PATH)

app.logger.info(
    "Customer churn prediction model loaded successfully."
)


# ==========================================
# 4. USER DATABASE MODEL
# ==========================================

class User(UserMixin, db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    name = db.Column(
        db.String(100),
        nullable=False
    )

    email = db.Column(
        db.String(150),
        unique=True,
        nullable=False
    )

    phone = db.Column(
        db.String(20),
        nullable=False
    )

    password_hash = db.Column(
        db.String(255),
        nullable=False
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )

    def set_password(self, password):

        self.password_hash = generate_password_hash(
            password
        )

    def check_password(self, password):

        return check_password_hash(
            self.password_hash,
            password
        )


# ==========================================
# 5. PREDICTION HISTORY DATABASE MODEL
# ==========================================

class Prediction(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False,
        index=True
    )

    churn_result = db.Column(
        db.String(20),
        nullable=False
    )

    churn_probability = db.Column(
        db.Float,
        nullable=False
    )

    risk_level = db.Column(
        db.String(20),
        nullable=False
    )

    # Stores the original customer details for viewing old reports.
    customer_data = db.Column(
        db.Text,
        nullable=True
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )


# ==========================================
# 6. LOGIN USER LOADER
# ==========================================

@login_manager.user_loader
def load_user(user_id):

    return db.session.get(
        User,
        int(user_id)
    )


# ==========================================
# 7. SIGNUP FORM
# ==========================================

class SignupForm(FlaskForm):

    name = StringField(
        "Full Name",
        validators=[
            DataRequired(),
            Length(min=2, max=100)
        ]
    )

    email = StringField(
        "Email Address",
        validators=[
            DataRequired(),
            Email(),
            Length(max=150)
        ]
    )

    phone = StringField(
        "Phone Number",
        validators=[
            DataRequired(),
            Regexp(
                r"^\+?[0-9]{10,15}$",
                message="Enter a valid phone number."
            )
        ]
    )

    password = PasswordField(
        "Password",
        validators=[
            DataRequired(),
            Length(min=8)
        ]
    )

    confirm_password = PasswordField(
        "Confirm Password",
        validators=[
            DataRequired(),
            EqualTo(
                "password",
                message="Passwords must match."
            )
        ]
    )

    submit = SubmitField("Create Account")


# ==========================================
# 8. LOGIN FORM
# ==========================================

class LoginForm(FlaskForm):

    email = StringField(
        "Email Address",
        validators=[
            DataRequired(),
            Email()
        ]
    )

    password = PasswordField(
        "Password",
        validators=[
            DataRequired()
        ]
    )

    submit = SubmitField("Log In")


# ==========================================
# 9. FORGOT PASSWORD FORM
# ==========================================

class ForgotPasswordForm(FlaskForm):

    email = StringField(
        "Email Address",
        validators=[
            DataRequired(),
            Email()
        ]
    )

    submit = SubmitField("Send OTP")


# ==========================================
# 10. OTP VERIFICATION FORM
# ==========================================

class VerifyOTPForm(FlaskForm):

    otp = StringField(
        "Enter OTP",
        validators=[
            DataRequired(),
            Length(min=6, max=6),
            Regexp(
                r"^[0-9]{6}$",
                message="Enter a valid 6-digit OTP."
            )
        ]
    )

    submit = SubmitField("Verify OTP")


# ==========================================
# 11. RESET PASSWORD FORM
# ==========================================

class ResetPasswordForm(FlaskForm):

    password = PasswordField(
        "New Password",
        validators=[
            DataRequired(),
            Length(min=8)
        ]
    )

    confirm_password = PasswordField(
        "Confirm New Password",
        validators=[
            DataRequired(),
            EqualTo(
                "password",
                message="Passwords must match."
            )
        ]
    )

    submit = SubmitField("Reset Password")


# ==========================================
# 12. SEND OTP EMAIL FUNCTION
# ==========================================

def send_otp_email(receiver_email, otp):
    """Send a password-reset OTP using Brevo's HTTPS API."""

    api_key = os.environ.get("BREVO_API_KEY")
    sender_email = app.config["MAIL_DEFAULT_SENDER"]

    if not api_key:
        raise RuntimeError(
            "BREVO_API_KEY is missing from the environment."
        )

    if not sender_email:
        raise RuntimeError(
            "MAIL_DEFAULT_SENDER is missing from the environment."
        )

    url = "https://api.brevo.com/v3/smtp/email"

    headers = {
        "accept": "application/json",
        "api-key": api_key,
        "content-type": "application/json"
    }

    payload = {
        "sender": {
            "name": "ChurnGuard AI",
            "email": sender_email
        },
        "to": [
            {
                "email": receiver_email
            }
        ],
        "subject": "ChurnGuard AI - Password Reset OTP",
        "textContent": (
            "Hello,\\n\\n"
            "Your ChurnGuard AI password reset OTP is: "
            f"{otp}\\n\\n"
            "This OTP is valid for 5 minutes.\\n"
            "Do not share this OTP with anyone.\\n\\n"
            "If you did not request a password reset, "
            "please ignore this email.\\n\\n"
            "Regards,\\n"
            "ChurnGuard AI Team"
        )
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=20
        )
    except requests.RequestException as error:
        app.logger.exception("Could not connect to the Brevo email API.")
        raise RuntimeError(
            "Could not connect to the email service."
        ) from error

    if not response.ok:
        # Do not log or expose the API key. Brevo's response body is
        # included to help diagnose sender and permission errors.
        app.logger.error(
            "Brevo API returned HTTP %s: %s",
            response.status_code,
            response.text[:1000]
        )
        raise RuntimeError(
            f"Brevo could not send the email (HTTP {response.status_code})."
        )

    app.logger.info("OTP email accepted by Brevo for delivery.")
# ==========================================
# 13. CREATE OTP HASH
# ==========================================

def create_otp_hash(otp):

    return hmac.new(
        app.config["SECRET_KEY"].encode(),
        otp.encode(),
        hashlib.sha256
    ).hexdigest()


# ==========================================
# 14. HOMEPAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# 15. SIGNUP
# ==========================================

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if current_user.is_authenticated:

        return redirect(url_for("dashboard"))

    form = SignupForm()

    if form.validate_on_submit():

        email = form.email.data.strip().lower()

        existing_user = db.session.scalar(
            db.select(User).filter_by(
                email=email
            )
        )

        if existing_user:

            flash(
                "An account with this email already exists.",
                "error"
            )

            return render_template(
                "signup.html",
                form=form
            )

        user = User(
            name=form.name.data.strip(),
            email=email,
            phone=form.phone.data.strip()
        )

        user.set_password(
            form.password.data
        )

        db.session.add(user)

        db.session.commit()

        login_user(user)

        flash(
            "Your account has been created successfully!",
            "success"
        )

        return redirect(
            url_for("dashboard")
        )

    return render_template(
        "signup.html",
        form=form
    )


# ==========================================
# 16. LOGIN
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if current_user.is_authenticated:

        return redirect(url_for("dashboard"))

    form = LoginForm()

    if form.validate_on_submit():

        email = form.email.data.strip().lower()

        user = db.session.scalar(
            db.select(User).filter_by(
                email=email
            )
        )

        if user and user.check_password(
            form.password.data
        ):

            login_user(user)

            flash(
                "Welcome back!",
                "success"
            )

            return redirect(
                url_for("dashboard")
            )

        flash(
            "Invalid email or password.",
            "error"
        )

    return render_template(
        "login.html",
        form=form
    )


# ==========================================
# 17. FORGOT PASSWORD - SEND OTP
# ==========================================

@app.route(
    "/forgot-password",
    methods=["GET", "POST"]
)
def forgot_password():

    form = ForgotPasswordForm()

    if form.validate_on_submit():

        email = form.email.data.strip().lower()

        user = db.session.scalar(
            db.select(User).filter_by(
                email=email
            )
        )

        if user:

            otp = f"{secrets.randbelow(1000000):06d}"

            otp_hash = create_otp_hash(otp)

            try:

                send_otp_email(
                    email,
                    otp
                )

                session["reset_email"] = email

                session["otp_hash"] = otp_hash

                session["otp_expiry"] = (
                    int(time.time()) + 300
                )

                session["otp_attempts"] = 0

                session["otp_last_sent"] = int(
                    time.time()
                )

                session["otp_verified"] = False

                flash(
                    "A verification code has been sent "
                    "to your registered email.",
                    "success"
                )

                return redirect(
                    url_for("verify_otp")
                )

            except Exception:

                app.logger.exception(
                    "OTP email delivery failed"
                )

                flash(
                    "Unable to send OTP right now. "
                    "Please try again later.",
                    "error"
                )

        else:

            flash(
                "If an account exists with this email, "
                "password reset instructions will be sent.",
                "success"
            )

    return render_template(
        "forgot_password.html",
        form=form
    )


# ==========================================
# 18. VERIFY OTP
# ==========================================

@app.route(
    "/verify-otp",
    methods=["GET", "POST"]
)
def verify_otp():

    if not session.get("otp_hash"):

        flash(
            "Please request a new OTP.",
            "error"
        )

        return redirect(
            url_for("forgot_password")
        )

    form = VerifyOTPForm()

    if form.validate_on_submit():

        current_time = int(time.time())

        if current_time > session.get(
            "otp_expiry", 0
        ):

            session.clear()

            flash(
                "OTP has expired. Please request a new one.",
                "error"
            )

            return redirect(
                url_for("forgot_password")
            )

        attempts = session.get(
            "otp_attempts", 0
        )

        if attempts >= 5:

            session.clear()

            flash(
                "Too many incorrect attempts. "
                "Please request a new OTP.",
                "error"
            )

            return redirect(
                url_for("forgot_password")
            )

        submitted_hash = create_otp_hash(
            form.otp.data
        )

        stored_hash = session.get(
            "otp_hash"
        )

        if hmac.compare_digest(
            submitted_hash,
            stored_hash
        ):

            session.pop(
                "otp_hash",
                None
            )

            session["otp_verified"] = True

            flash(
                "OTP verified successfully!",
                "success"
            )

            return redirect(
                url_for("reset_password")
            )

        else:

            session["otp_attempts"] = (
                attempts + 1
            )

            flash(
                "Incorrect OTP. Please try again.",
                "error"
            )

    return render_template(
        "verify_otp.html",
        form=form
    )


# ==========================================
# 19. RESET PASSWORD
# ==========================================

@app.route(
    "/reset-password",
    methods=["GET", "POST"]
)
def reset_password():

    if not session.get("otp_verified"):

        flash(
            "Please verify your OTP first.",
            "error"
        )

        return redirect(
            url_for("forgot_password")
        )

    if int(time.time()) > session.get(
        "otp_expiry", 0
    ):

        session.clear()

        flash(
            "Password reset session expired. "
            "Please request a new OTP.",
            "error"
        )

        return redirect(
            url_for("forgot_password")
        )

    email = session.get(
        "reset_email"
    )

    user = db.session.scalar(
        db.select(User).filter_by(
            email=email
        )
    )

    if not user:

        session.clear()

        flash(
            "Unable to reset your password. "
            "Please try again.",
            "error"
        )

        return redirect(
            url_for("forgot_password")
        )

    form = ResetPasswordForm()

    if form.validate_on_submit():

        user.set_password(
            form.password.data
        )

        db.session.commit()

        session.clear()

        flash(
            "Your password has been reset successfully. "
            "Please log in.",
            "success"
        )

        return redirect(
            url_for("login")
        )

    return render_template(
        "reset_password.html",
        form=form
    )


# ==========================================
# 20. DASHBOARD
# ==========================================

@app.route("/dashboard")
@login_required
def dashboard():

    recent_predictions = Prediction.query.filter_by(
        user_id=current_user.id
    ).order_by(
        Prediction.created_at.desc()
    ).limit(5).all()

    return render_template(
        "dashboard.html",
        user=current_user,
        recent_predictions=recent_predictions
    )


# ==========================================
# 21. CUSTOMER CHURN PREDICTION
# ==========================================

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():

    if request.method == "POST":

        try:

            # Read customer details

            customer_data = {
                "gender": request.form.get("gender"),
                "SeniorCitizen": int(request.form.get("SeniorCitizen")),
                "Partner": request.form.get("Partner"),
                "Dependents": request.form.get("Dependents"),
                "tenure": int(request.form.get("tenure")),
                "PhoneService": request.form.get("PhoneService"),
                "MultipleLines": request.form.get("MultipleLines"),
                "InternetService": request.form.get("InternetService"),
                "OnlineSecurity": request.form.get("OnlineSecurity"),
                "OnlineBackup": request.form.get("OnlineBackup"),
                "DeviceProtection": request.form.get("DeviceProtection"),
                "TechSupport": request.form.get("TechSupport"),
                "StreamingTV": request.form.get("StreamingTV"),
                "StreamingMovies": request.form.get("StreamingMovies"),
                "Contract": request.form.get("Contract"),
                "PaperlessBilling": request.form.get("PaperlessBilling"),
                "PaymentMethod": request.form.get("PaymentMethod"),
                "MonthlyCharges": float(request.form.get("MonthlyCharges")),
                "TotalCharges": float(request.form.get("TotalCharges"))
            }

            # Validate categorical values

            allowed_values = {
                "gender": ["Male", "Female"],
                "Partner": ["Yes", "No"],
                "Dependents": ["Yes", "No"],
                "PhoneService": ["Yes", "No"],
                "MultipleLines": ["Yes", "No", "No phone service"],
                "InternetService": ["DSL", "Fiber optic", "No"],
                "OnlineSecurity": ["Yes", "No", "No internet service"],
                "OnlineBackup": ["Yes", "No", "No internet service"],
                "DeviceProtection": ["Yes", "No", "No internet service"],
                "TechSupport": ["Yes", "No", "No internet service"],
                "StreamingTV": ["Yes", "No", "No internet service"],
                "StreamingMovies": ["Yes", "No", "No internet service"],
                "Contract": ["Month-to-month", "One year", "Two year"],
                "PaperlessBilling": ["Yes", "No"],
                "PaymentMethod": [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            }

            for field, choices in allowed_values.items():

                if customer_data[field] not in choices:
                    raise ValueError(
                        f"Invalid value for {field}."
                    )

            # Validate numeric values

            if customer_data["SeniorCitizen"] not in [0, 1]:
                raise ValueError(
                    "Invalid Senior Citizen value."
                )

            if not 0 <= customer_data["tenure"] <= 72:
                raise ValueError(
                    "Tenure must be between 0 and 72 months."
                )

            if not 0 <= customer_data["MonthlyCharges"] <= 200:
                raise ValueError(
                    "Monthly charges must be between 0 and 200."
                )

            if not 0 <= customer_data["TotalCharges"] <= 10000:
                raise ValueError(
                    "Total charges must be between 0 and 10000."
                )

            # Convert customer details to DataFrame

            input_df = pd.DataFrame(
                [customer_data]
            )

            # Predict churn

            prediction = model.predict(
                input_df
            )[0]

            # Calculate churn probability

            classes = list(model.classes_)

            churn_index = classes.index(1)

            probability = model.predict_proba(
                input_df
            )[0][churn_index]

            probability_percent = round(
                float(probability) * 100,
                2
            )

            # Prediction result

            if int(prediction) == 1:

                churn_result = "Churn"

            else:

                churn_result = "No Churn"

            # Risk category

            if probability < 0.30:

                risk_level = "Low"

            elif probability < 0.60:

                risk_level = "Medium"

            else:

                risk_level = "High"

            # Save prediction history

            new_prediction = Prediction(
                user_id=current_user.id,
                churn_result=churn_result,
                churn_probability=probability_percent,
                risk_level=risk_level,
                customer_data=json.dumps(customer_data)
            )

            db.session.add(new_prediction)

            db.session.commit()

            return render_template(
                "prediction.html",
                user=current_user,
                result=churn_result,
                probability=probability_percent,
                risk=risk_level
            )

        except (ValueError, TypeError, KeyError) as error:

            db.session.rollback()

            flash(
                f"Please check your customer details: {error}",
                "error"
            )

        except Exception:

            db.session.rollback()

            app.logger.exception(
                "Customer prediction failed"
            )

            flash(
                "Unable to make prediction. Please try again.",
                "error"
            )

    return render_template(
        "prediction.html",
        user=current_user
    )


# ==========================================
# 22. PREDICTION HISTORY
# ==========================================

@app.route("/history")
@login_required
def history():

    predictions = Prediction.query.filter_by(
        user_id=current_user.id
    ).order_by(
        Prediction.created_at.desc()
    ).all()

    return render_template(
        "history.html",
        user=current_user,
        predictions=predictions
    )


# ==========================================
# 23. VIEW A SAVED PREDICTION REPORT
# ==========================================

@app.route("/prediction/<int:prediction_id>")
@login_required
def view_prediction(prediction_id):

    # Restrict access to reports belonging to the logged-in user.
    prediction = Prediction.query.filter_by(
        id=prediction_id,
        user_id=current_user.id
    ).first_or_404()

    customer_data = None

    if prediction.customer_data:
        try:
            customer_data = json.loads(prediction.customer_data)
        except (TypeError, json.JSONDecodeError):
            app.logger.exception(
                "Could not read saved customer data for prediction %s",
                prediction.id
            )

    return render_template(
        "prediction_report.html",
        user=current_user,
        prediction=prediction,
        customer_data=customer_data
    )


# ==========================================
# 24. LOGOUT
# ==========================================

@app.route("/logout")
@login_required
def logout():

    logout_user()

    session.clear()

    flash(
        "You have been logged out successfully.",
        "success"
    )

    return redirect(
        url_for("home")
    )


# ==========================================
# 23. CREATE DATABASE TABLES
# ==========================================

with app.app_context():

    db.create_all()

    # db.create_all() does not add columns to existing tables.
    # This small migration safely adds customer_data to older databases.
    from sqlalchemy import inspect

    inspector = inspect(db.engine)
    table_names = inspector.get_table_names()

    if "prediction" in table_names:
        existing_columns = [
            column["name"]
            for column in inspector.get_columns("prediction")
        ]

        if "customer_data" not in existing_columns:
            with db.engine.begin() as connection:
                connection.exec_driver_sql(
                    "ALTER TABLE prediction ADD COLUMN customer_data TEXT"
                )


# ==========================================
# 25. RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(debug=False)