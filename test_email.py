
import os
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv

load_dotenv()

email_address = os.getenv("MAIL_USERNAME")
app_password = os.getenv("MAIL_PASSWORD")
sender = os.getenv("MAIL_DEFAULT_SENDER")

if not all([email_address, app_password, sender]):
    raise ValueError("Please check your Gmail settings in the .env file.")

message = EmailMessage()
message["Subject"] = "ChurnGuard AI - Email Configuration Test"
message["From"] = sender
message["To"] = email_address

message.set_content("""
Hello!

Your Gmail SMTP configuration is working successfully.

ChurnGuard AI can now send emails.

This is a test message, not an OTP.
""")

try:
    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(email_address, app_password)
        server.send_message(message)

    print("SUCCESS: Test email sent successfully!")

except Exception as error:
    print("Email sending failed.")
    print("Error:", error)
