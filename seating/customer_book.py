"""One guest book for every Harley's camera.

The cash counter and the seating cameras write here. A person seen on
another camera stays the same guest and the same visit. A new visit
starts only after they have been out of every camera for a while.
"""

import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np

IST = timezone(timedelta(hours=5, minutes=30))
VISIT_GAP_SEC = 20 * 60
MATCH = 0.36
SURE = 0.46
NEW_AGREE = 0.58
NEW_HITS = 2
SHOP_CAP = 12
MAX_ANGLES = 4

CAMERA_NAMES = {
    'cash_counter_top': 'Cash counter top',
    'cash_counter_FR': 'Cash counter front right',
    'cash_counter_FL': 'Cash counter front left',
    'customers_close': 'Customer seating close',
    'customers_wide': 'Customer seating wide',
}


def place_name(camera_id, place=''):
    return CAMERA_NAMES.get(camera_id) or (place or '').strip() or camera_id


def face_is_clear(face):
    """True when the detector sees a real face, not a cushion, shirt, or blur."""
    if face is None or len(face) < 15:
        return False
    score = float(face[-1])
    width, height = float(face[2]), float(face[3])
    if score < 0.50 or width < 16 or height < 16:
        return False
    left_eye = np.array([float(face[4]), float(face[5])], dtype=np.float32)
    right_eye = np.array([float(face[6]), float(face[7])], dtype=np.float32)
    eye = float(np.linalg.norm(right_eye - left_eye))
    if eye < 6:
        return False
    if abs(float(right_eye[1] - left_eye[1])) > eye * 0.6:
        return False
    eye_y = float((left_eye[1] + right_eye[1]) * 0.5)
    nose_y = float(face[9])
    mouth_y = float(face[11] + face[13]) * 0.5
    if nose_y < eye_y or mouth_y < nose_y:
        return False
    return True


def _get(state, key, default=None):
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def _set(state, key, value):
    if isinstance(state, dict):
        state[key] = value
    else:
        setattr(state, key, value)


def consider(state, emb, photo, camera_id, place, book):
    """Attach this face to the shared book. Returns the guest code, or None."""
    if book is None or emb is None:
        return None
    guest_id, code, score = book.identify(emb)
    if score >= SURE or (score >= MATCH and _get(state, 'guest_candidate') == guest_id and int(_get(state, 'guest_hits', 0) or 0) >= 1):
        _set(state, 'customer_id', guest_id)
        _set(state, 'customer_code', code)
        _set(state, 'guest_emb', None)
        book.touch(guest_id, camera_id, place, photo, emb)
        return code
    if score >= MATCH:
        if _get(state, 'guest_candidate') == guest_id:
            _set(state, 'guest_hits', int(_get(state, 'guest_hits', 0) or 0) + 1)
        else:
            _set(state, 'guest_candidate', guest_id)
            _set(state, 'guest_hits', 1)
        if int(_get(state, 'guest_hits', 0) or 0) >= 2:
            _set(state, 'customer_id', guest_id)
            _set(state, 'customer_code', code)
            _set(state, 'guest_emb', None)
            book.touch(guest_id, camera_id, place, photo, emb)
            return code
        return None
    if score >= 0.32:
        return None
    pending = _get(state, 'guest_emb')
    if pending is None or float(np.dot(np.asarray(pending, dtype=np.float32), emb)) < NEW_AGREE:
        _set(state, 'guest_emb', emb)
        _set(state, 'guest_photo', photo or '')
        _set(state, 'new_hits', 1)
        return None
    hits = int(_get(state, 'new_hits', 1) or 1) + 1
    _set(state, 'new_hits', hits)
    if hits < NEW_HITS:
        return None
    guest_id, code = book.create(emb, photo or _get(state, 'guest_photo', '') or '', camera_id, place)
    if not guest_id:
        return None
    _set(state, 'customer_id', guest_id)
    _set(state, 'customer_code', code)
    _set(state, 'guest_emb', None)
    return code


class CustomerBook:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=8)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute('PRAGMA journal_mode=WAL')
        self.conn.execute('PRAGMA busy_timeout=5000')
        self.matrix = None
        self.people = []
        self.loaded_at = 0.0
        self._init()

    def _init(self):
        with self.lock:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS customers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT,
                    embedding_json TEXT,
                    photo_b64 TEXT,
                    first_seen REAL,
                    last_seen REAL
                );
                CREATE TABLE IF NOT EXISTS customer_visits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    customer_id INTEGER,
                    started_at REAL,
                    ended_at REAL,
                    last_seen REAL,
                    seconds REAL,
                    cameras TEXT,
                    places TEXT,
                    day TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_customer_visits_guest ON customer_visits (customer_id);
            """)
            try:
                self.conn.execute("ALTER TABLE customers ADD COLUMN angles_json TEXT")
            except Exception:
                pass
            self.conn.commit()
        self._close_stale(time.time())
        self._reload(force=True)

    def _reload(self, force=False):
        now = time.time()
        if not force and (now - self.loaded_at) < 2.0:
            return
        self.loaded_at = now
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, code, embedding_json, angles_json FROM customers WHERE embedding_json IS NOT NULL AND embedding_json != ''"
            ).fetchall()
        vecs = []
        people = []
        for row in rows:
            raw_angles = []
            try:
                raw_angles = json.loads(row['angles_json'] or '[]')
            except Exception:
                raw_angles = []
            if not raw_angles:
                raw_angles = [json.loads(row['embedding_json'])]
            code = row['code'] or f"GUEST-{row['id']:03d}"
            for raw in raw_angles:
                try:
                    arr = np.asarray(raw, dtype=np.float32).flatten()
                except Exception:
                    continue
                if arr.size != 512:
                    continue
                norm = float(np.linalg.norm(arr))
                if norm < 1e-6:
                    continue
                vecs.append(arr / norm)
                people.append({'id': row['id'], 'code': code})
        if vecs:
            self.matrix = np.vstack(vecs).astype(np.float32)
            self.people = people
        else:
            self.matrix = None
            self.people = []

    def identify(self, emb):
        self._reload()
        if self.matrix is None:
            return None, None, 0.0
        vector = np.asarray(emb, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(vector))
        if norm < 1e-6:
            return None, None, 0.0
        sims = self.matrix @ (vector / norm)
        idx = int(np.argmax(sims))
        person = self.people[idx]
        return person['id'], person['code'], float(sims[idx])

    def touch(self, guest_id, camera_id, place, photo='', emb=None):
        now = time.time()
        label = place_name(camera_id, place)
        day = datetime.fromtimestamp(now, IST).strftime('%Y-%m-%d')
        with self.lock:
            row = self.conn.execute(
                "SELECT id, started_at, last_seen, ended_at, cameras, places FROM customer_visits "
                "WHERE customer_id = ? ORDER BY id DESC LIMIT 1",
                (guest_id,),
            ).fetchone()
            continue_visit = row is not None and (now - float(row['last_seen'] or row['started_at'] or now)) <= VISIT_GAP_SEC
            if continue_visit:
                cameras = _load_list(row['cameras'])
                places = _load_list(row['places'])
                if camera_id not in cameras:
                    cameras.append(camera_id)
                if label not in places:
                    places.append(label)
                started = float(row['started_at'] or now)
                self.conn.execute(
                    "UPDATE customer_visits SET ended_at = NULL, last_seen = ?, seconds = ?, cameras = ?, places = ? WHERE id = ?",
                    (now, max(0.0, now - started), json.dumps(cameras), json.dumps(places), row['id']),
                )
            else:
                self.conn.execute(
                    "INSERT INTO customer_visits (customer_id, started_at, last_seen, seconds, cameras, places, day) "
                    "VALUES (?, ?, ?, 0, ?, ?, ?)",
                    (guest_id, now, now, json.dumps([camera_id]), json.dumps([label]), day),
                )
            if photo:
                current = self.conn.execute("SELECT photo_b64 FROM customers WHERE id = ?", (guest_id,)).fetchone()
                if current is not None and not current['photo_b64']:
                    self.conn.execute("UPDATE customers SET photo_b64 = ? WHERE id = ?", (photo, guest_id))
            if emb is not None:
                self._append_angle(guest_id, emb)
            self.conn.execute("UPDATE customers SET last_seen = ? WHERE id = ?", (now, guest_id))
            self.conn.commit()

    def _append_angle(self, guest_id, emb):
        vector = np.asarray(emb, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(vector))
        if norm < 1e-6:
            return
        vector = vector / norm
        row = self.conn.execute(
            "SELECT embedding_json, angles_json FROM customers WHERE id = ?", (guest_id,)
        ).fetchone()
        if row is None:
            return
        try:
            angles = json.loads(row['angles_json'] or '[]')
        except Exception:
            angles = []
        if not angles and row['embedding_json']:
            try:
                angles = [json.loads(row['embedding_json'])]
            except Exception:
                angles = []
        best = 0.0
        for raw in angles:
            arr = np.asarray(raw, dtype=np.float32).flatten()
            if arr.size != 512:
                continue
            arr_norm = float(np.linalg.norm(arr))
            if arr_norm < 1e-6:
                continue
            best = max(best, float(np.dot(arr / arr_norm, vector)))
        if angles and best >= 0.82:
            return
        if len(angles) >= MAX_ANGLES:
            return
        angles.append([round(float(v), 6) for v in vector.tolist()])
        self.conn.execute("UPDATE customers SET angles_json = ? WHERE id = ?", (json.dumps(angles), guest_id))
        self.loaded_at = 0.0

    def create(self, emb, photo, camera_id, place):
        vector = np.asarray(emb, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(vector))
        if norm < 1e-6:
            return None, None
        vector = vector / norm
        now = time.time()
        with self.lock:
            open_count = self.conn.execute(
                "SELECT COUNT(DISTINCT customer_id) FROM customer_visits WHERE ended_at IS NULL AND last_seen >= ?",
                (now - VISIT_GAP_SEC,),
            ).fetchone()[0]
            if int(open_count or 0) >= SHOP_CAP:
                return None, None
            rows = self.conn.execute(
                "SELECT id, code, embedding_json, angles_json FROM customers WHERE embedding_json IS NOT NULL AND embedding_json != ''"
            ).fetchall()
            best_id, best_code, best_score = None, None, 0.0
            for row in rows:
                raw_angles = []
                try:
                    raw_angles = json.loads(row['angles_json'] or '[]')
                except Exception:
                    raw_angles = []
                if not raw_angles:
                    try:
                        raw_angles = [json.loads(row['embedding_json'])]
                    except Exception:
                        continue
                for raw in raw_angles:
                    try:
                        arr = np.asarray(raw, dtype=np.float32).flatten()
                    except Exception:
                        continue
                    if arr.size != 512:
                        continue
                    arr_norm = float(np.linalg.norm(arr))
                    if arr_norm < 1e-6:
                        continue
                    score = float(np.dot(arr / arr_norm, vector))
                    if score > best_score:
                        best_id, best_code, best_score = row['id'], row['code'], score
            if best_id is not None and best_score >= MATCH:
                guest_id, code = best_id, best_code
                created = False
            else:
                raw = json.dumps([round(float(v), 6) for v in vector.tolist()])
                cur = self.conn.execute(
                    "INSERT INTO customers (code, embedding_json, photo_b64, first_seen, last_seen) VALUES ('', ?, ?, ?, ?)",
                    (raw, photo or '', now, now),
                )
                guest_id = cur.lastrowid
                code = f'GUEST-{guest_id:03d}'
                self.conn.execute("UPDATE customers SET code = ? WHERE id = ?", (code, guest_id))
                self.conn.commit()
                created = True
        self.loaded_at = 0.0
        self.touch(guest_id, camera_id, place, photo if created else '', vector)
        if created:
            print(f'New guest {code} on {place_name(camera_id, place)}', flush=True)
        return guest_id, code

    def _close_stale(self, now):
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, started_at, last_seen FROM customer_visits WHERE ended_at IS NULL"
            ).fetchall()
            for row in rows:
                last = float(row['last_seen'] or row['started_at'] or now)
                if now - last <= VISIT_GAP_SEC:
                    continue
                started = float(row['started_at'] or last)
                self.conn.execute(
                    "UPDATE customer_visits SET ended_at = ?, seconds = ? WHERE id = ?",
                    (last, max(0.0, last - started), row['id']),
                )
            self.conn.commit()

    def report(self):
        now = time.time()
        self._close_stale(now)
        today = datetime.fromtimestamp(now, IST).strftime('%Y-%m-%d')
        with self.lock:
            people = self.conn.execute(
                "SELECT id, code, photo_b64, first_seen, last_seen FROM customers ORDER BY last_seen DESC LIMIT 200"
            ).fetchall()
            visits = self.conn.execute(
                "SELECT customer_id, started_at, ended_at, last_seen, seconds, cameras, places, day FROM customer_visits ORDER BY id"
            ).fetchall()
        grouped = {}
        for visit in visits:
            grouped.setdefault(visit['customer_id'], []).append(visit)
        guests = []
        in_shop = 0
        today_ids = set()
        repeat_ids = set()
        stay_samples = []
        for person in people:
            rows = grouped.get(person['id'], [])
            if len(rows) >= 2:
                repeat_ids.add(person['id'])
            total = 0.0
            latest = None
            here = False
            visit_rows = []
            for visit in rows:
                started = float(visit['started_at'] or now)
                last = float(visit['last_seen'] or started)
                if visit['ended_at'] is None and (now - last) <= VISIT_GAP_SEC:
                    seconds = max(0.0, now - started)
                    here = True
                else:
                    seconds = float(visit['seconds'] if visit['seconds'] is not None else max(0.0, last - started))
                total += seconds
                stay_samples.append(seconds)
                if visit['day'] == today:
                    today_ids.add(person['id'])
                latest = visit
                visit_rows.append({
                    'started': _stamp(started),
                    'seconds': int(seconds),
                    'places': _load_list(visit['places']),
                    'open': visit['ended_at'] is None and (now - last) <= VISIT_GAP_SEC,
                })
            if here:
                in_shop += 1
                today_ids.add(person['id'])
            if latest is not None and latest['day'] == today:
                today_ids.add(person['id'])
            count = len(rows)
            guests.append({
                'id': person['id'],
                'code': person['code'],
                'photo': person['photo_b64'] or '',
                'first_seen': _stamp(person['first_seen']),
                'last_seen': _stamp(person['last_seen']),
                'in_shop': here,
                'visits': count,
                'possible_repeats': max(0, count - 1),
                'total_seconds': int(total),
                'average_seconds': int(total / count) if count else 0,
                'places': [] if latest is None else _load_list(latest['places']),
                'visit_rows': list(reversed(visit_rows[-6:])),
            })
        return {
            'now': _stamp(now),
            'gap_minutes': int(VISIT_GAP_SEC / 60),
            'in_shop': in_shop,
            'guests_today': len(today_ids),
            'repeat_guests': len(repeat_ids),
            'average_stay_seconds': int(sum(stay_samples) / len(stay_samples)) if stay_samples else 0,
            'average_order': None,
            'guests': guests,
        }


def _load_list(raw):
    try:
        value = json.loads(raw or '[]')
    except Exception:
        return []
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item]


def _stamp(ts):
    if not ts:
        return ''
    return datetime.fromtimestamp(float(ts), IST).strftime('%Y-%m-%d %H:%M')
