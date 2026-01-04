import os
from pathlib import Path
try:
    import firebase_admin
    from firebase_admin import credentials, firestore, storage
except Exception:
    firebase_admin = None
    credentials = None


BASE_DIR = Path(__file__).resolve().parent.parent
SERVICE_ACCOUNT = BASE_DIR / 'blacktop-159ce-firebase-adminsdk-fbsvc-2a176c861b.json'

firestore_client = None
storage_bucket = None

if firebase_admin and SERVICE_ACCOUNT.exists():
    cred = credentials.Certificate(str(SERVICE_ACCOUNT))
    try:
        app = firebase_admin.initialize_app(cred, {
            'storageBucket': os.environ.get('FIREBASE_STORAGE_BUCKET')
        })
    except ValueError:
        # already initialized
        app = firebase_admin.get_app()
    try:
        firestore_client = firestore.client()
    except Exception:
        firestore_client = None
    try:
        storage_bucket = storage.bucket() if storage else None
    except Exception:
        storage_bucket = None
