import os
import sys
import secrets
import tempfile
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.model_engine import PlantDiseaseEngine, ModelNotAvailableError

FRONTEND_TEMPLATES = os.path.join(PROJECT_ROOT, 'frontend', 'templates')
FRONTEND_STATIC = os.path.join(PROJECT_ROOT, 'frontend', 'static')

# Safe upload folder for Vercel Serverless environment
if os.environ.get('VERCEL'):
    UPLOAD_FOLDER = os.path.join(tempfile.gettempdir(), 'uploads')
else:
    UPLOAD_FOLDER = os.path.join(FRONTEND_STATIC, 'uploads')

try:
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
except Exception:
    UPLOAD_FOLDER = tempfile.gettempdir()

app = Flask(
    __name__,
    template_folder=FRONTEND_TEMPLATES,
    static_folder=FRONTEND_STATIC
)

def _resolve_flask_secret_key():
    """
    Loads Flask SECRET_KEY from FLASK_SECRET_KEY environment variable.
    Fails securely in production if missing; falls back to an ephemeral
    cryptographically random key for local development only.
    """
    secret_key = os.environ.get('FLASK_SECRET_KEY', '').strip()
    if secret_key:
        return secret_key

    is_production = (
        os.environ.get('FLASK_ENV', '').strip().lower() == 'production'
        or os.environ.get('APP_ENV', '').strip().lower() == 'production'
        or os.environ.get('ENV', '').strip().lower() == 'production'
        or bool(os.environ.get('VERCEL', '').strip())
    )
    if is_production:
        raise RuntimeError(
            "FLASK_SECRET_KEY environment variable must be set in production environments."
        )

    return secrets.token_hex(32)


app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max limit
app.config['SECRET_KEY'] = _resolve_flask_secret_key()
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# ============================================================
# FEEDBACK & CONTACT EMAIL CONFIGURATION
# ============================================================
# Configure the three recipient email addresses below:
FEEDBACK_RECIPIENT_EMAILS = [
    "admin1@plantguard.ai",
    "support@plantguard.ai",
    "agronomy-team@plantguard.ai"
]

# SMTP Configuration (can also be set via Environment Variables)
SMTP_SERVER = os.environ.get('SMTP_SERVER', 'smtp.gmail.com')
SMTP_PORT = int(os.environ.get('SMTP_PORT', 587))
SMTP_USERNAME = os.environ.get('SMTP_USERNAME', '')  # e.g., 'your-email@gmail.com'
SMTP_PASSWORD = os.environ.get('SMTP_PASSWORD', '')  # e.g., 'your-app-password'
SMTP_USE_TLS = os.environ.get('SMTP_USE_TLS', 'True').lower() in ('true', '1', 't')
SMTP_SENDER_EMAIL = os.environ.get('SMTP_SENDER_EMAIL', SMTP_USERNAME or 'noreply@plantguard.ai')

def dispatch_feedback_email_notification(name, email, message):
    """
    Dispatches the user's feedback/contact details to the 3 configured recipient email addresses.
    Runs after message is successfully received/validated.
    """
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    subject = f"[PlantGuard AI] New Contact / Feedback Message from {name}"

    body_text = f"""
======================================================
PLANTGUARD AI - CONTACT & FEEDBACK DISPATCH
======================================================
Date & Time : {timestamp_str}
Sender Name : {name}
Sender Email: {email}
------------------------------------------------------
Message Content:
{message}
======================================================
"""

    body_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body {{ font-family: 'Segoe UI', Arial, sans-serif; background-color: #f8fafc; color: #1e293b; margin: 0; padding: 20px; }}
            .email-container {{ max-width: 600px; margin: 0 auto; background: #ffffff; border-radius: 12px; border: 1px solid #e2e8f0; overflow: hidden; box-shadow: 0 4px 12px rgba(0,0,0,0.05); }}
            .header {{ background: linear-gradient(135deg, #16a34a, #15803d); color: #ffffff; padding: 24px; text-align: center; }}
            .header h1 {{ margin: 0; font-size: 22px; font-weight: 700; }}
            .content {{ padding: 24px; }}
            .field-row {{ margin-bottom: 16px; }}
            .field-label {{ font-size: 13px; font-weight: 700; color: #64748b; text-transform: uppercase; margin-bottom: 4px; }}
            .field-value {{ font-size: 15px; color: #0f172a; font-weight: 600; }}
            .message-box {{ background: #f1f5f9; border-left: 4px solid #16a34a; padding: 16px; border-radius: 6px; font-size: 15px; line-height: 1.6; color: #000000; white-space: pre-wrap; }}
            .footer {{ background: #f8fafc; border-top: 1px solid #e2e8f0; padding: 16px; text-align: center; font-size: 12px; color: #94a3b8; }}
        </style>
    </head>
    <body>
        <div class="email-container">
            <div class="header">
                <h1>🌿 PlantGuard AI Notification</h1>
                <p style="margin: 6px 0 0 0; opacity: 0.9; font-size: 14px;">New Contact & Feedback Message</p>
            </div>
            <div class="content">
                <div class="field-row">
                    <div class="field-label">Sender Full Name</div>
                    <div class="field-value">{name}</div>
                </div>
                <div class="field-row">
                    <div class="field-label">Sender Email</div>
                    <div class="field-value"><a href="mailto:{email}" style="color: #16a34a; text-decoration: none;">{email}</a></div>
                </div>
                <div class="field-row">
                    <div class="field-label">Dispatched At</div>
                    <div class="field-value">{timestamp_str}</div>
                </div>
                <div class="field-row">
                    <div class="field-label">User Message</div>
                    <div class="message-box">{message}</div>
                </div>
            </div>
            <div class="footer">
                This is an automated dispatch from the PlantGuard AI Platform.
            </div>
        </div>
    </body>
    </html>
    """

    if SMTP_USERNAME and SMTP_PASSWORD:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From'] = SMTP_SENDER_EMAIL
        msg['To'] = ", ".join(FEEDBACK_RECIPIENT_EMAILS)
        msg['Reply-To'] = email

        msg.attach(MIMEText(body_text, 'plain'))
        msg.attach(MIMEText(body_html, 'html'))

        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=15) as server:
            if SMTP_USE_TLS:
                server.starttls()
            server.login(SMTP_USERNAME, SMTP_PASSWORD)
            server.sendmail(SMTP_SENDER_EMAIL, FEEDBACK_RECIPIENT_EMAILS, msg.as_string())
    else:
        # Development / Default mode when SMTP credentials are not configured yet
        print(f"[Email Dispatch Simulation] Notification generated for {len(FEEDBACK_RECIPIENT_EMAILS)} recipients:")
        for r_email in FEEDBACK_RECIPIENT_EMAILS:
            print(f" -> Dispatched to: {r_email}")
        print(f"From: {name} <{email}> | Content: {message}")

ALLOWED_EXTENSIONS = {
    'png', 'jpg', 'jpeg', 'webp', 'bmp'}

# In-memory scan history (resets on server restart)
scan_history = []
next_id = 1

def allowed_file(filename, file_obj=None):
    if filename and '.' in filename:
        ext = filename.rsplit('.', 1)[1].lower().strip()
        if ext in ALLOWED_EXTENSIONS:
            return True
    
    # Check MIME content type if available
    if file_obj:
        ctype = getattr(file_obj, 'content_type', '') or getattr(file_obj, 'mimetype', '')
        if ctype and ctype.lower().startswith('image/'):
            return True
            
    return False

@app.after_request
def add_cache_and_cors_headers(response):
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, DELETE, OPTIONS'
    return response

# ==========================================
# PAGE ROUTING (SPA & Direct Access)
# ==========================================
ALLOWED_PAGES = ['home', 'about', 'howitworks', 'faq', 'contact', 'workspace']

@app.route('/')
@app.route('/index')
@app.route('/index.html')
@app.route('/home')
@app.route('/home.html')
def home_page():
    return render_template('home.html')

@app.route('/howitworks')
@app.route('/howitworks.html')
def howitworks_page():
    return render_template('howitworks.html')

@app.route('/workspace')
@app.route('/workspace.html')
def workspace_page():
    return render_template('workspace.html')

@app.route('/about')
@app.route('/about.html')
def about_page():
    return render_template('about.html')

@app.route('/faq')
@app.route('/faq.html')
def faq_page():
    return render_template('faq.html')

@app.route('/contact')
@app.route('/contact.html')
def contact_page():
    return render_template('contact.html')

@app.route('/page/<page_name>')
def serve_page(page_name):
    clean_name = page_name.replace('.html', '')
    if clean_name not in ALLOWED_PAGES:
        return 'Page not found', 404
    return render_template(f'{clean_name}.html')

@app.route('/static/uploads/<path:filename>')
def serve_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory(FRONTEND_STATIC, filename)

# ==========================================
# API ENDPOINTS
# ==========================================
@app.route('/api/predict', methods=['POST'])
def predict():
    global next_id
    try:
        file = request.files.get('file') or request.files.get('fileInput') or request.files.get('image')
        if not file or not file.filename:
            return jsonify({'success': False, 'error': 'No image file uploaded. Please select a plant leaf image.'}), 400

        # Validate file extension or image MIME type
        if not allowed_file(file.filename, file):
            return jsonify({
                'success': False,
                'error': 'Unsupported file format. Please upload a valid leaf image (JPG, PNG, WEBP, JFIF, BMP, TIFF).'
            }), 400

        # Extract or default extension
        orig_filename = file.filename
        ext = 'jpg'
        if '.' in orig_filename:
            raw_ext = orig_filename.rsplit('.', 1)[1].lower().strip()
            if raw_ext in ALLOWED_EXTENSIONS:
                ext = raw_ext

        # Safe filename generation
        raw_base = orig_filename.rsplit('.', 1)[0] if '.' in orig_filename else orig_filename
        clean_base = secure_filename(raw_base)
        if not clean_base or clean_base.strip() == '':
            clean_base = "leaf_sample"

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_filename = f"{timestamp}_{clean_base}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)
        file.save(filepath)

        # AI Disease Inference
        try:
            result = PlantDiseaseEngine.analyze_leaf(filepath)
        except ModelNotAvailableError as model_err:
            return jsonify({'success': False, 'error': str(model_err)}), 503
        except Exception as leaf_err:
            return jsonify({'success': False, 'error': f'Image analysis failed: {str(leaf_err)}'}), 400

        relative_image_path = f"/static/uploads/{saved_filename}"

        record = {
            'id': next_id,
            'filename': saved_filename,
            'image_path': relative_image_path,
            'crop': result['crop'],
            'disease': result['disease'],
            'status': result['status'],
            'confidence': result['confidence'],
            'treatment': result.get('treatment', ''),
            'created_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        scan_history.insert(0, record)
        next_id += 1

        return jsonify({
            'success': True,
            'data': result,
            'image_path': relative_image_path
        })
    except Exception as e:
        return jsonify({'success': False, 'error': f'Internal analysis error: {str(e)}'}), 500

@app.route('/api/contact', methods=['POST'])
def handle_contact():
    try:
        data = request.get_json(silent=True) or request.form
        name = (data.get('name') or '').strip()
        email = (data.get('email') or '').strip()
        message = (data.get('message') or '').strip()

        if not name or not email or not message:
            return jsonify({'success': False, 'error': 'All fields are required.'}), 400

        # Dispatch feedback/inquiry email notification to the 3 configured recipient addresses
        try:
            dispatch_feedback_email_notification(name, email, message)
        except Exception as mail_err:
            print(f"[Email Error] Dispatch failed: {mail_err}")
            return jsonify({
                'success': False,
                'error': f'Failed to dispatch email notification: {str(mail_err)}'
            }), 500

        return jsonify({
            'success': True,
            'message': 'Message dispatched and forwarded to team successfully.'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': f'Failed to process message: {str(e)}'}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    total_scans = len(scan_history)
    healthy_scans = sum(1 for r in scan_history if r['status'] == 'Healthy')
    infected_scans = sum(1 for r in scan_history if r['status'] == 'Infected')

    display_total = max(10500, 10500 + total_scans)

    return jsonify({
        'success': True,
        'stats': {
            'total_scans': display_total,
            'db_scans': total_scans,
            'healthy_scans': healthy_scans,
            'infected_scans': infected_scans
        }
    })

@app.route('/api/history', methods=['GET'])
def get_history():
    return jsonify({
        'success': True,
        'count': len(scan_history),
        'data': scan_history
    })

@app.route('/api/history/clear', methods=['DELETE'])
def clear_history():
    global next_id
    count = len(scan_history)
    scan_history.clear()
    next_id = 1
    return jsonify({'success': True, 'deleted': count})

@app.route('/api/history/<int:record_id>', methods=['DELETE'])
def delete_history_record(record_id):
    global scan_history
    original_len = len(scan_history)
    scan_history = [r for r in scan_history if r['id'] != record_id]
    if len(scan_history) == original_len:
        return jsonify({'success': False, 'error': 'Record not found'}), 404
    return jsonify({'success': True, 'deleted_id': record_id})
