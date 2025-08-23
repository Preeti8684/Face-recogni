import os
import io
import base64
import datetime
from typing import Tuple, List, Optional

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file, session, redirect, url_for
import pandas as pd
from pymongo import MongoClient
from pymongo.collection import Collection

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import util  # noqa: E402


app = Flask(__name__, template_folder='templates', static_folder='static')
app.secret_key = os.environ.get('FLASK_SECRET', 'dev-secret-change-me')


DB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'db'))
LOG_CSV = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'log.csv'))
LOG_XLSX = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'attendance.xlsx'))

os.makedirs(DB_DIR, exist_ok=True)

# MongoDB setup
MONGODB_URI = os.environ.get('MONGODB_URI', 'mongodb://localhost:27017')
MONGO_DB_NAME = os.environ.get('MONGO_DB', 'face_attendance')
mongo_client: MongoClient = MongoClient(MONGODB_URI)
mongo_db = mongo_client[MONGO_DB_NAME]
users_col: Collection = mongo_db['users']              # { _id, name, embedding: [floats], created_at }
attendance_col: Collection = mongo_db['attendance']    # { _id, name, timestamp, direction }
unknowns_col: Collection = mongo_db['unknowns']        # { _id, timestamp, note }


def decode_data_url_to_bgr(data_url: str) -> np.ndarray:
    if data_url.startswith('data:image'):
        header, b64data = data_url.split(',', 1)
    else:
        b64data = data_url
    image_bytes = base64.b64decode(b64data)
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img_bgr


def append_log(name: str, direction: str) -> None:
    timestamp = datetime.datetime.now()
    # Store in MongoDB
    attendance_col.insert_one({'name': name, 'timestamp': timestamp, 'direction': direction})
    # Also maintain CSV/Excel for quick export; guard Excel if openpyxl is missing
    record = {'name': name, 'timestamp': timestamp, 'direction': direction}
    if os.path.exists(LOG_CSV):
        df = pd.read_csv(LOG_CSV)
        df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    else:
        df = pd.DataFrame([record])
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df.to_csv(LOG_CSV, index=False)
    try:
        df.to_excel(LOG_XLSX, index=False)
    except Exception:
        pass


def get_all_user_embeddings() -> List[tuple]:
    docs = list(users_col.find({}, {'name': 1, 'embedding': 1}))
    result: List[tuple] = []
    for d in docs:
        name = d.get('name')
        embedding_list = d.get('embedding') or []
        if name and isinstance(embedding_list, list) and len(embedding_list) > 0:
            result.append((name, np.array(embedding_list)))
    return result


def recognize_from_mongo(img_bgr: np.ndarray) -> str:
    import face_recognition
    enc = face_recognition.face_encodings(img_bgr)
    if len(enc) == 0:
        return 'no_persons_found'
    unknown = enc[0]
    candidates = get_all_user_embeddings()
    if not candidates:
        return 'unknown_person'
    names = [c[0] for c in candidates]
    known_embs = [c[1] for c in candidates]
    matches = face_recognition.compare_faces(known_embs, unknown)
    if any(matches):
        idx = matches.index(True)
        return names[idx]
    return 'unknown_person'


@app.route('/')
def index():
    return redirect(url_for('start'))


@app.get('/start')
def start():
    return render_template('start.html')


@app.post('/start')
def start_post():
    name = (request.form.get('name') or '').strip()
    if not name:
        return redirect(url_for('start'))
    session['pending_name'] = name
    return redirect(url_for('register_page'))


@app.get('/register')
def register_page():
    name = session.get('pending_name')
    if not name:
        return redirect(url_for('start'))
    return render_template('register.html', name=name)


@app.get('/attendance')
def attendance_page():
    return render_template('attendance.html')


@app.post('/api/login')
def api_login():
    data = request.get_json(silent=True) or {}
    image_data = data.get('image')
    if not image_data:
        return jsonify({'ok': False, 'error': 'no_image'}), 400
    frame = decode_data_url_to_bgr(image_data)
    name = recognize_from_mongo(frame)
    if name in ['unknown_person', 'no_persons_found']:
        # record unknown attempt
        unknowns_col.insert_one({'timestamp': datetime.datetime.now(), 'note': name})
        return jsonify({'ok': False, 'error': name}), 200
    append_log(name, 'in')
    return jsonify({'ok': True, 'name': name})


@app.post('/api/logout')
def api_logout():
    data = request.get_json(silent=True) or {}
    image_data = data.get('image')
    if not image_data:
        return jsonify({'ok': False, 'error': 'no_image'}), 400
    frame = decode_data_url_to_bgr(image_data)
    name = recognize_from_mongo(frame)
    if name in ['unknown_person', 'no_persons_found']:
        unknowns_col.insert_one({'timestamp': datetime.datetime.now(), 'note': name})
        return jsonify({'ok': False, 'error': name}), 200
    append_log(name, 'out')
    return jsonify({'ok': True, 'name': name})


@app.post('/api/register')
def api_register():
    data = request.get_json(silent=True) or {}
    image_data = data.get('image')
    # Prefer session name if present
    name = (session.get('pending_name') or data.get('name') or '').strip()
    for ch in ['<', '>', ':', '"', '/', '\\', '|', '?', '*']:
        name = name.replace(ch, '_')
    name = name.rstrip(' .')
    if not image_data or not name:
        return jsonify({'ok': False, 'error': 'invalid_input'}), 400

    frame = decode_data_url_to_bgr(image_data)
    import face_recognition  # local import to avoid web startup cost if not needed
    encodings = face_recognition.face_encodings(frame)
    if len(encodings) == 0:
        return jsonify({'ok': False, 'error': 'no_persons_found'}), 200

    embeddings = encodings[0]
    # Upsert user in MongoDB
    users_col.update_one({'name': name}, {
        '$set': {
            'name': name,
            'embedding': embeddings.tolist(),
            'created_at': datetime.datetime.now(),
        }
    }, upsert=True)

    return jsonify({'ok': True, 'name': name})


@app.post('/api/auto_attend')
def api_auto_attend():
    data = request.get_json(silent=True) or {}
    image_data = data.get('image')
    if not image_data:
        return jsonify({'ok': False, 'error': 'no_image'}), 400
    frame = decode_data_url_to_bgr(image_data)
    name = recognize_from_mongo(frame)
    if name in ['unknown_person', 'no_persons_found']:
        unknowns_col.insert_one({'timestamp': datetime.datetime.now(), 'note': name})
        return jsonify({'ok': False, 'error': name}), 200
    now = datetime.datetime.now()
    start_of_day = datetime.datetime(now.year, now.month, now.day)
    end_of_day = start_of_day + datetime.timedelta(days=1)
    # Only one 'in' record per person per day
    existing = attendance_col.find_one({'name': name, 'direction': 'in', 'timestamp': {'$gte': start_of_day, '$lt': end_of_day}})
    if not existing:
        append_log(name, 'in')
        return jsonify({'ok': True, 'name': name, 'marked': True})
    return jsonify({'ok': True, 'name': name, 'marked': False})


@app.get('/api/records')
def api_records():
    # Prefer MongoDB for records
    docs = list(attendance_col.find({}, {'_id': 0}))
    # Fallback: CSV if Mongo is empty but CSV exists
    if not docs and os.path.exists(LOG_CSV):
        df = pd.read_csv(LOG_CSV).fillna('')
        records = df.to_dict(orient='records')
        return jsonify({'ok': True, 'records': records})
    # Normalize timestamps to isoformat
    records = []
    for d in docs:
        ts = d.get('timestamp')
        if isinstance(ts, datetime.datetime):
            ts_str = ts.isoformat()
        else:
            ts_str = str(ts)
        records.append({'name': d.get('name', ''), 'timestamp': ts_str, 'direction': d.get('direction', '')})
    return jsonify({'ok': True, 'records': records})


@app.get('/api/records.xlsx')
def download_excel():
    # Build Excel from MongoDB on demand
    docs = list(attendance_col.find({}, {'_id': 0}))
    df = pd.DataFrame(docs)
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    try:
        df.to_excel(LOG_XLSX, index=False)
    except Exception:
        # minimal fallback: write CSV if excel backend missing
        df.to_csv(LOG_CSV, index=False)
        return send_file(LOG_CSV, as_attachment=True, download_name='attendance.csv')
    return send_file(LOG_XLSX, as_attachment=True, download_name='attendance.xlsx')


def create_app() -> Flask:
    return app


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '5000'))
    app.run(host='0.0.0.0', port=port, debug=True)


