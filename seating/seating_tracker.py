"""Harley's customer seating monitor.

A table timer starts when anyone stays seated inside a drawn table zone.
Anyone seated is a customer. Face photos are not used to decide that.
The table returns to available once the seat is empty.

The customer book on /customers remembers a face, how long they sat,
and how many times that face came back. A face match never changes
whether a table is seated.
"""

import base64
import json
import os
import sqlite3
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from customer_book import CustomerBook, consider, face_is_clear

os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp|loglevel;error')

import cv2
import numpy as np

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
DB_PATH = os.environ.get('SEATING_DB', str(ROOT / 'seating.db'))
PORT = int(os.environ.get('SEATING_PORT', '8193'))
IST = timezone(timedelta(hours=5, minutes=30))

GITHUB = ROOT.parent.parent
ATTENDANCE_BACKEND = Path(os.environ.get(
    'ATTENDANCE_BACKEND',
    str(GITHUB / 'medanta-hospital-attendance' / 'backend'),
))
ATTENDANCE_DB = os.environ.get('FACE_TRACKER_DB', str(ATTENDANCE_BACKEND / 'face_tracker.db'))
ATTENDANCE_MODELS = ATTENDANCE_BACKEND / 'models'

POSE_CANDIDATES = [
    GITHUB / 'medanta-hospital-cash-counter-monitor' / 'yolo11n-pose.pt',
    GITHUB / 'medanta-hospital-icu-ppe-tracker' / 'backend' / 'models' / 'yolo11n-pose.pt',
]
YUNET_CANDIDATES = [
    ATTENDANCE_MODELS / 'face_detection_yunet_2023mar.onnx',
    GITHUB / 'medanta-hospital-cash-counter-monitor' / 'backend' / 'models' / 'face_detection_yunet_2023mar.onnx',
]

PERSON_CONF = float(os.environ.get('SEATING_PERSON_CONF', '0.18'))
FACE_SIM = float(os.environ.get('EMPLOYEE_FACE_SIM', '0.50'))
SEAT_CONFIRM_SEC = float(os.environ.get('SEATING_SEAT_SECONDS', '2'))
EMPTY_CONFIRM_SEC = float(os.environ.get('SEATING_EMPTY_SECONDS', '2'))
STAFF_STILL_SEC = float(os.environ.get('SEATING_STAFF_STILL_SECONDS', '4'))
INFER_GAP_SEC = float(os.environ.get('SEATING_INFER_GAP', '0.12'))
STILL_PX = 90.0
STAFF_NEAR_FRAC = 0.07

ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

CAKE_CONF = float(os.environ.get('CAKE_CONF', '0.40'))
CAKE_GAP_SEC = float(os.environ.get('CAKE_GAP_SEC', '1.0'))
MOCK_CAKE_ORDER = {
    'order_no': 'HK-1041',
    'table': 'Table 1',
    'camera_id': 'customers_close',
    'item': 'Cake',
    'quantity': 1,
}

DEFAULT_CAMERAS = [
    {
        'id': 'customers_close',
        'name': 'Customer Seating Area Close',
        'url': 'rtsp://124.123.89.162:31554/live/customers_close',
    },
    {
        'id': 'customers_wide',
        'name': 'Customer Seating Area Wide',
        'url': 'rtsp://124.123.89.162:31554/live/customers_wide',
    },
]

STATE_LABELS = {
    'AVAILABLE': 'Available',
    'CUSTOMER_DETECTED': 'Customer detected',
    'SEATED_PENDING': 'Sitting down',
    'WAITING_FOR_STAFF': 'Seated',
    'STAFF_APPROACHING': 'Staff approaching',
    'ATTENDANCE_CANDIDATE': 'Confirming attendance',
    'STAFF_ATTENDED': 'Attended',
    'SERVICE_ACTIVE': 'In service',
    'COMPLETED': 'Completed',
    'UNATTENDED': 'Left unattended',
}


def cake_phrase(count):
    number = int(count)
    word = 'cake' if number == 1 else 'cakes'
    return f'{number} {word}'


def ist_stamp(ts=None):
    moment = datetime.fromtimestamp(ts or time.time(), IST)
    return moment.strftime('%Y-%m-%d %H:%M:%S')


def first_existing(paths):
    for path in paths:
        if Path(path).exists():
            return Path(path)
    return None


def poly_area(poly):
    if len(poly) < 3:
        return 0.0
    area = 0.0
    for i, (x1, y1) in enumerate(poly):
        x2, y2 = poly[(i + 1) % len(poly)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def point_distance(px, py, poly, width, height):
    """Signed pixel distance. Positive means the point is inside the zone."""
    if len(poly) < 3:
        return -1e9
    pts = np.array([[p[0] * width, p[1] * height] for p in poly], dtype=np.float32)
    return float(cv2.pointPolygonTest(pts, (float(px), float(py)), True))


def seated_from_pose(kxy, kcf):
    """True when the knees are folded up toward the hips. None when the pose is unclear."""
    if kxy is None or len(kxy) < 15:
        return None

    def usable(index):
        if kcf is None:
            return True
        return float(kcf[index]) >= 0.30

    shoulders = [i for i in (5, 6) if usable(i)]
    hips = [i for i in (11, 12) if usable(i)]
    knees = [i for i in (13, 14) if usable(i)]
    if not shoulders or not hips or not knees:
        return None
    shoulder_y = float(np.mean([kxy[i][1] for i in shoulders]))
    hip_y = float(np.mean([kxy[i][1] for i in hips]))
    knee_y = float(np.mean([kxy[i][1] for i in knees]))
    torso = hip_y - shoulder_y
    if torso < 14:
        return None
    thigh = knee_y - hip_y
    return thigh < torso * 0.72


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(1.0, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return inter / union


class Store:
    def __init__(self, path):
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=8)
        self.conn.row_factory = sqlite3.Row
        self._init()

    def _init(self):
        with self.lock:
            cur = self.conn.cursor()
            cur.executescript("""
                CREATE TABLE IF NOT EXISTS cameras (
                    id TEXT PRIMARY KEY,
                    name TEXT,
                    url TEXT,
                    active INTEGER DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS zones (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT,
                    name TEXT,
                    polygon TEXT,
                    capacity INTEGER DEFAULT 4,
                    enabled INTEGER DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    zone_id INTEGER,
                    camera_id TEXT,
                    zone_name TEXT,
                    status TEXT,
                    seated_at REAL,
                    attended_at REAL,
                    cleared_at REAL,
                    wait_seconds REAL,
                    staff_id TEXT,
                    staff_name TEXT
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
            """)
            cur.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('green_seconds', '120')")
            cur.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('yellow_seconds', '240')")
            for cam in DEFAULT_CAMERAS:
                cur.execute(
                    "INSERT INTO cameras (id, name, url, active) VALUES (?, ?, ?, 1) "
                    "ON CONFLICT(id) DO UPDATE SET name = excluded.name, url = excluded.url, active = 1",
                    (cam['id'], cam['name'], cam['url']),
                )
            # A session left open by an older process should not keep a timer running.
            cutoff = time.time() - 7200
            cur.execute(
                "UPDATE sessions SET status = 'unattended', cleared_at = ?, wait_seconds = ? - seated_at "
                "WHERE cleared_at IS NULL AND seated_at < ?",
                (time.time(), time.time(), cutoff),
            )
            self.conn.commit()

    def cameras(self):
        with self.lock:
            rows = self.conn.execute("SELECT * FROM cameras WHERE active = 1 ORDER BY name").fetchall()
        return [dict(row) for row in rows]

    def zones(self, camera_id=None):
        with self.lock:
            if camera_id:
                rows = self.conn.execute(
                    "SELECT * FROM zones WHERE camera_id = ? ORDER BY id", (camera_id,)
                ).fetchall()
            else:
                rows = self.conn.execute("SELECT * FROM zones ORDER BY id").fetchall()
        out = []
        for row in rows:
            item = dict(row)
            try:
                item['polygon'] = json.loads(item['polygon'] or '[]')
            except Exception:
                item['polygon'] = []
            item['enabled'] = bool(item['enabled'])
            out.append(item)
        return out

    def add_zone(self, camera_id, name, polygon, capacity):
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO zones (camera_id, name, polygon, capacity, enabled) VALUES (?, ?, ?, ?, 1)",
                (camera_id, name, json.dumps(polygon), int(capacity)),
            )
            self.conn.commit()
            return cur.lastrowid

    def delete_zone(self, zone_id):
        with self.lock:
            self.conn.execute("DELETE FROM zones WHERE id = ?", (int(zone_id),))
            self.conn.commit()

    def settings(self):
        with self.lock:
            rows = self.conn.execute("SELECT key, value FROM settings").fetchall()
        data = {row['key']: row['value'] for row in rows}
        green = max(15, int(float(data.get('green_seconds', 120))))
        yellow = max(green + 15, int(float(data.get('yellow_seconds', 240))))
        return {'green_seconds': green, 'yellow_seconds': yellow}

    def save_settings(self, green, yellow):
        green = max(15, min(900, int(green)))
        yellow = max(green + 15, min(1800, int(yellow)))
        with self.lock:
            self.conn.execute("UPDATE settings SET value = ? WHERE key = 'green_seconds'", (str(green),))
            self.conn.execute("UPDATE settings SET value = ? WHERE key = 'yellow_seconds'", (str(yellow),))
            self.conn.commit()
        return {'green_seconds': green, 'yellow_seconds': yellow}

    def open_session(self, zone_id, camera_id, zone_name, seated_at):
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO sessions (zone_id, camera_id, zone_name, status, seated_at) VALUES (?, ?, ?, 'waiting', ?)",
                (zone_id, camera_id, zone_name, seated_at),
            )
            self.conn.commit()
            return cur.lastrowid

    def mark_attended(self, session_id, attended_at, wait_seconds, staff_id, staff_name):
        with self.lock:
            self.conn.execute(
                "UPDATE sessions SET status = 'attended', attended_at = ?, wait_seconds = ?, staff_id = ?, staff_name = ? "
                "WHERE id = ? AND attended_at IS NULL",
                (attended_at, wait_seconds, staff_id, staff_name, session_id),
            )
            self.conn.commit()

    def close_session(self, session_id, status, cleared_at):
        with self.lock:
            row = self.conn.execute("SELECT seated_at, attended_at, wait_seconds FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row is None:
                return
            wait_seconds = row['wait_seconds']
            if wait_seconds is None and row['seated_at']:
                end = row['attended_at'] or cleared_at
                wait_seconds = max(0.0, end - row['seated_at'])
            self.conn.execute(
                "UPDATE sessions SET status = ?, cleared_at = ?, wait_seconds = ? WHERE id = ?",
                (status, cleared_at, wait_seconds, session_id),
            )
            self.conn.commit()

    def open_sessions(self):
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM sessions WHERE cleared_at IS NULL ORDER BY id"
            ).fetchall()
        return [dict(row) for row in rows]

    def history(self, limit=40):
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(row) for row in rows]

    def today_sessions(self):
        start = datetime.now(IST).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        with self.lock:
            rows = self.conn.execute(
                "SELECT status, wait_seconds FROM sessions WHERE seated_at >= ?", (start,)
            ).fetchall()
        return [dict(row) for row in rows]


class Grabber(threading.Thread):
    def __init__(self, url):
        super().__init__(daemon=True, name='seating-grab')
        self.url = url
        self.frame = None
        self.preview_jpeg = None
        self.preview_at = 0.0
        self._last_encode = 0.0
        self.lock = threading.Lock()
        self.connected = False
        self.error = None
        self.running = True

    def run(self):
        os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|loglevel;error'
        while self.running:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            if not cap.isOpened():
                self.connected = False
                self.error = 'Camera did not open'
                time.sleep(3)
                continue
            self.connected = True
            self.error = None
            fails = 0
            while self.running:
                got = False
                for _ in range(3):
                    if not cap.grab():
                        got = False
                        break
                    got = True
                ok, frame = cap.retrieve() if got else (False, None)
                if not ok or frame is None:
                    fails += 1
                    if fails > 40:
                        break
                    time.sleep(0.04)
                    continue
                fails = 0
                now = time.time()
                with self.lock:
                    self.frame = frame
                if now - self._last_encode >= 0.12:
                    self._last_encode = now
                    view_h, view_w = frame.shape[:2]
                    view = frame
                    if view_w > 960:
                        view = cv2.resize(frame, (960, max(1, int(view_h * 960 / view_w))))
                    ok_j, buf = cv2.imencode('.jpg', view, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                    if ok_j:
                        with self.lock:
                            self.preview_jpeg = buf.tobytes()
                            self.preview_at = now
            cap.release()
            self.connected = False
            self.error = 'Camera disconnected'
            time.sleep(2)

    def latest(self):
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def stop(self):
        self.running = False


class Vision:
    def __init__(self):
        self.lock = threading.Lock()
        self.pose = None
        self.pose_error = None
        self.face_detector = None
        self.arcface = None
        self.arcface_input = None
        self.gallery_matrix = None
        self.gallery_people = []
        self.gallery_loaded_at = 0.0
        self.cake = None
        self.cake_names = {}
        self._load_pose()
        self._load_faces()
        self._load_cake()

    def _load_pose(self):
        path = first_existing(POSE_CANDIDATES)
        if path is None:
            self.pose_error = 'Pose model was not found'
            print('Notice: yolo11n-pose.pt was not found. Table timers cannot see people.', flush=True)
            return
        try:
            from ultralytics import YOLO
            self.pose = YOLO(str(path))
            print(f'Pose model ready: {path.name}', flush=True)
        except Exception as exc:
            self.pose_error = str(exc)
            print(f'Notice: pose model failed to load: {exc}', flush=True)

    def _load_faces(self):
        det_path = first_existing(YUNET_CANDIDATES)
        rec_path = ATTENDANCE_MODELS / 'w600k_mbf.onnx'
        if det_path is not None:
            try:
                self.face_detector = cv2.FaceDetectorYN.create(
                    model=str(det_path),
                    config='',
                    input_size=(320, 320),
                    score_threshold=0.45,
                    nms_threshold=0.3,
                    top_k=50,
                    backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
                    target_id=cv2.dnn.DNN_TARGET_CPU,
                )
            except Exception as exc:
                print(f'Notice: staff face detector failed: {exc}', flush=True)
        if rec_path.exists():
            try:
                import onnxruntime as ort
                self.arcface = ort.InferenceSession(str(rec_path), providers=['CPUExecutionProvider'])
                self.arcface_input = self.arcface.get_inputs()[0].name
                print('Staff face match ready (attendance gallery).', flush=True)
            except Exception as exc:
                print(f'Notice: staff face model failed: {exc}', flush=True)
        else:
            print(f'Notice: {rec_path} was not found.', flush=True)
        self.refresh_gallery(force=True)

    def refresh_gallery(self, force=False):
        now = time.time()
        if not force and (now - self.gallery_loaded_at) < 45:
            return
        self.gallery_loaded_at = now
        if self.arcface is None or not os.path.exists(ATTENDANCE_DB):
            self.gallery_matrix = None
            self.gallery_people = []
            return
        try:
            conn = sqlite3.connect(ATTENDANCE_DB, timeout=5)
            rows = conn.execute(
                "SELECT id, name, embedding_json FROM unique_visitors "
                "WHERE embedding_json IS NOT NULL AND embedding_json != ''"
            ).fetchall()
            conn.close()
        except Exception as exc:
            print(f'Staff gallery read failed: {exc}', flush=True)
            return
        vecs = []
        people = []
        for emp_id, name, raw in rows:
            try:
                arr = np.asarray(json.loads(raw), dtype=np.float32).flatten()
            except Exception:
                continue
            if arr.size != 512:
                continue
            norm = float(np.linalg.norm(arr))
            if norm < 1e-6:
                continue
            vecs.append(arr / norm)
            people.append({'id': emp_id, 'name': (name or '').strip() or emp_id})
        if vecs:
            self.gallery_matrix = np.vstack(vecs).astype(np.float32)
            self.gallery_people = people
            print(f'Staff gallery loaded: {len(people)} employees.', flush=True)
        else:
            self.gallery_matrix = None
            self.gallery_people = []

    def _load_cake(self):
        path = first_existing([
            ROOT / 'models' / 'cakeBest.pt',
            Path(r'c:\Users\Admin\Downloads\cakeBest.pt\cakeBest.pt'),
        ])
        if path is None:
            print('Notice: cakeBest.pt was not found. Table 1 order check is off.', flush=True)
            return
        try:
            from ultralytics import YOLO
            self.cake = YOLO(str(path))
            self.cake_names = dict(self.cake.names or {})
            print(f'Cake model ready: {path.name} {self.cake_names}', flush=True)
        except Exception as exc:
            print(f'Notice: cake model failed to load: {exc}', flush=True)

    def detect_cakes(self, frame):
        if self.cake is None or frame is None or frame.size == 0:
            return []
        results = self.cake.predict(frame, conf=CAKE_CONF, verbose=False, imgsz=960, device='cpu')
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        found = []
        for box, conf, cls_id in zip(boxes, confs, classes):
            name = str(self.cake_names.get(int(cls_id), '')).strip().lower()
            if name != 'cake':
                continue
            found.append({
                'bbox': [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                'conf': float(conf),
            })
        return found

    def detect(self, frame):
        if self.pose is None:
            return []
        with self.lock:
            results = self.pose.predict(frame, conf=PERSON_CONF, verbose=False, imgsz=1600, device='cpu')
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        kxy = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else None
        kcf = None
        if result.keypoints is not None and result.keypoints.conf is not None:
            kcf = result.keypoints.conf.cpu().numpy()
        found = []
        for i, box in enumerate(boxes):
            det = {
                'bbox': (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                'conf': float(confs[i]),
                'kxy': None if kxy is None else kxy[i],
                'kcf': None if kcf is None else kcf[i],
            }
            if reliable_person(det):
                found.append(det)
        return found

    def embed_face(self, frame, bbox, clear_only=False):
        """Return a normalised face vector and a small portrait, or (None, '')."""
        if self.face_detector is None or self.arcface is None:
            return None, ''
        x1, y1, x2, y2 = [int(v) for v in bbox]
        height = max(1, y2 - y1)
        ox, oy = max(0, x1), max(0, y1)
        crop = frame[oy:min(frame.shape[0], y1 + int(height * 0.62)), ox:min(frame.shape[1], x2)]
        if crop.size == 0 or crop.shape[0] < 36 or crop.shape[1] < 36:
            return None, ''
        try:
            with self.lock:
                self.face_detector.setInputSize((crop.shape[1], crop.shape[0]))
                _, faces = self.face_detector.detect(crop)
                if faces is None or len(faces) == 0:
                    return None, ''
                face = max(faces, key=lambda item: float(item[-1]))
                if float(face[-1]) < 0.45 or len(face) < 14:
                    return None, ''
                if clear_only and not face_is_clear(face):
                    return None, ''
                pts = np.array([
                    [face[4] + ox, face[5] + oy],
                    [face[6] + ox, face[7] + oy],
                    [face[8] + ox, face[9] + oy],
                    [face[10] + ox, face[11] + oy],
                    [face[12] + ox, face[13] + oy],
                ], dtype=np.float32)
                tform, _ = cv2.estimateAffinePartial2D(pts, ARCFACE_DST)
                if tform is None:
                    return None, ''
                warped = cv2.warpAffine(frame, tform, (112, 112), borderValue=0.0)
                blob = np.transpose((warped.astype(np.float32) - 127.5) / 127.5, (2, 0, 1))[np.newaxis, ...]
                emb = self.arcface.run(None, {self.arcface_input: blob})[0][0]
                norm = float(np.linalg.norm(emb))
                if norm < 1e-6:
                    return None, ''
                ok, buf = cv2.imencode('.jpg', warped, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                photo = base64.b64encode(buf).decode('ascii') if ok else ''
                return (emb / norm).astype(np.float32), photo
        except Exception:
            return None, ''

    def staff_score(self, emb):
        if emb is None or self.gallery_matrix is None:
            return 0.0
        sims = self.gallery_matrix @ emb
        return float(sims[int(np.argmax(sims))])

    def match_employee(self, frame, bbox):
        if self.gallery_matrix is None:
            return None, None, 0.0
        emb, _photo = self.embed_face(frame, bbox)
        if emb is None:
            return None, None, 0.0
        score = self.staff_score(emb)
        if score < FACE_SIM:
            return None, None, score
        sims = self.gallery_matrix @ emb
        person = self.gallery_people[int(np.argmax(sims))]
        return person['id'], person['name'], score


class CameraRuntime:
    def __init__(self, camera, store):
        self.camera = camera
        self.store = store
        self.grabber = Grabber(camera['url'])
        self.tracks = []
        self.next_id = 1
        self.zones = {}
        self.jpeg = None
        self.raw_jpeg = None
        self.persons = 0
        self.staff = 0
        self.last_face_track = 0
        self._restore_sessions()

    def _restore_sessions(self):
        # An open wait from an earlier run is not a person sitting there now.
        now = time.time()
        for row in self.store.open_sessions():
            if row['camera_id'] != self.camera['id']:
                continue
            status = 'completed' if row['attended_at'] else 'unattended'
            self.store.close_session(row['id'], status, now)

    def zone_runtime(self, zone_id):
        rt = self.zones.get(zone_id)
        if rt is None:
            rt = {
                'session_id': None,
                'seated_at': None,
                'attended_at': None,
                'status': None,
                'staff_id': None,
                'staff_name': None,
                'empty_since': None,
                'staff_still_since': None,
                'customer_ids': set(),
                'state': 'AVAILABLE',
                'had_real_customer': False,
            }
            self.zones[zone_id] = rt
        return rt


def body_points(bbox):
    """Points across the torso and lap. A seated guest counts when any of these meet the table zone."""
    x1, y1, x2, y2 = bbox
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    points = []
    for fy in (0.38, 0.55, 0.72, 0.88):
        for fx in (0.30, 0.50, 0.70):
            points.append((x1 + width * fx, y1 + height * fy))
    return points


def person_at_zone(bbox, poly, width, height):
    """True when the person is sitting in the marked table, even if the box only overlaps it."""
    margin = 0.04 * min(width, height)
    for px, py in body_points(bbox):
        if point_distance(px, py, poly, width, height) >= -margin:
            return True
    xs = [p[0] * width for p in poly]
    ys = [p[1] * height for p in poly]
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)
    x1, y1, x2, y2 = bbox
    pad_x = (x2 - x1) * 0.12
    pad_y = (y2 - y1) * 0.1
    return (x1 - pad_x) <= cx <= (x2 + pad_x) and (y1 - pad_y) <= cy <= (y2 + pad_y)


def anchor_point(bbox):
    return body_points(bbox)[1]


def looks_like_uniform(frame, bbox):
    """Navy shirt. A light-coloured guest is not treated as staff on a weak face match."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    height = max(1, y2 - y1)
    width = max(1, x2 - x1)
    top = y1 + int(height * 0.28)
    bottom = y1 + int(height * 0.58)
    left = x1 + int(width * 0.28)
    right = x2 - int(width * 0.28)
    torso = frame[max(0, top):max(0, bottom), max(0, left):max(0, right)]
    if torso.size == 0 or torso.shape[0] < 8 or torso.shape[1] < 8:
        return False
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    hue, sat, val = [float(v) for v in hsv.reshape(-1, 3).mean(axis=0)]
    return 90 <= hue <= 135 and sat >= 45 and val <= 170


def reliable_person(det):
    """A chair or cushion is not a customer. A seated person has a head and a body."""
    kcf = det.get('kcf')
    conf = float(det.get('conf') or 0)
    x1, y1, x2, y2 = det['bbox']
    tall = (y2 - y1) / max(1.0, x2 - x1)
    if kcf is None or len(kcf) < 13:
        return conf >= 0.55 and tall >= 0.45
    head = max(float(kcf[i]) for i in (0, 1, 2, 3, 4))
    body = [float(kcf[i]) for i in (5, 6, 11, 12)]
    body_ok = sum(1 for score in body if score >= 0.25) >= 2
    # The empty sofa is a flat, low-score box. A real guest is either a clear
    # detection or an upright body with a visible head.
    if conf >= 0.30 and head >= 0.20 and body_ok and tall >= 0.42:
        return True
    if conf >= 0.18 and tall >= 0.55 and head >= 0.35 and body_ok:
        return True
    return False


def looks_seated(det, bbox):
    pose = seated_from_pose(det.get('kxy'), det.get('kcf'))
    if pose is not None:
        return pose
    x1, y1, x2, y2 = bbox
    return ((y2 - y1) / max(1.0, x2 - x1)) < 1.35


class CakeWatch:
    """Compares cakes on Table 1 with the mock till order."""

    def __init__(self, engine):
        self.engine = engine
        self.jpeg = None
        self.seen = 0
        self.status = 'waiting'
        self.alert = False
        self.message = f"{MOCK_CAKE_ORDER['table']} is waiting. The till ordered {cake_phrase(MOCK_CAKE_ORDER['quantity'])}."
        self.alerts = []
        self.checked_at = 0.0
        self._pending = None
        self._hits = 0
        self._was_wrong = False
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True, name='cake-order')
        self.thread.start()

    def _loop(self):
        while self.running and self.engine.running:
            time.sleep(CAKE_GAP_SEC)
            try:
                self._check()
            except Exception as exc:
                print(f'Cake order check error: {exc}', flush=True)

    def _table_zone(self):
        camera_id = MOCK_CAKE_ORDER['camera_id']
        for zone in self.engine.store.zones(camera_id):
            if str(zone.get('name') or '').strip().lower() == MOCK_CAKE_ORDER['table'].lower() and len(zone.get('polygon') or []) >= 3:
                return zone
        return None

    def _check(self):
        runtime = self.engine.cameras.get(MOCK_CAKE_ORDER['camera_id'])
        if runtime is None:
            return
        frame = runtime.grabber.latest()
        if frame is None:
            return
        height, width = frame.shape[:2]
        zone = self._table_zone()
        cakes = []
        if zone is not None:
            xs = [point[0] * width for point in zone['polygon']]
            ys = [point[1] * height for point in zone['polygon']]
            pad_x = width * 0.06
            pad_y = height * 0.06
            x1 = max(0, int(min(xs) - pad_x))
            y1 = max(0, int(min(ys) - pad_y))
            x2 = min(width, int(max(xs) + pad_x))
            y2 = min(height, int(max(ys) + pad_y))
            crop = frame[y1:y2, x1:x2]
            for item in self.engine.vision.detect_cakes(crop):
                box = item['bbox']
                abs_box = [box[0] + x1, box[1] + y1, box[2] + x1, box[3] + y1]
                cx = (abs_box[0] + abs_box[2]) * 0.5
                cy = (abs_box[1] + abs_box[3]) * 0.5
                if point_distance(cx, cy, zone['polygon'], width, height) >= 0:
                    cakes.append({'bbox': abs_box, 'conf': item['conf']})
        count = len(cakes)
        if count == self._pending:
            self._hits += 1
        else:
            self._pending = count
            self._hits = 1
        if self._hits >= 2:
            self.seen = count
        ordered = int(MOCK_CAKE_ORDER['quantity'])
        table = MOCK_CAKE_ORDER['table']
        if self.seen <= 0:
            status = 'waiting'
            alert = False
            message = f'{table} is waiting. The till ordered {cake_phrase(ordered)}.'
        elif self.seen == ordered:
            status = 'match'
            alert = False
            message = f'{table} matches the order. {cake_phrase(self.seen).capitalize()} is on the table.'
        else:
            status = 'wrong'
            alert = True
            verb = 'is' if self.seen == 1 else 'are'
            message = (
                f'Wrong order at {table}. The till ordered {cake_phrase(ordered)}. '
                f'{cake_phrase(self.seen).capitalize()} {verb} on the table.'
            )
        if alert and not self._was_wrong:
            self.alerts.insert(0, {
                'at': ist_stamp(),
                'table': table,
                'order_no': MOCK_CAKE_ORDER['order_no'],
                'ordered': ordered,
                'served': self.seen,
                'message': message,
            })
            self.alerts = self.alerts[:12]
            print(message, flush=True)
        self._was_wrong = alert
        self.status = status
        self.alert = alert
        self.message = message
        self.checked_at = time.time()
        self._draw(frame, zone, cakes, width, height)

    def _draw(self, frame, zone, cakes, width, height):
        overlay = frame.copy()
        scale = max(0.85, width / 1600.0)
        thick = max(2, width // 700)
        font = cv2.FONT_HERSHEY_SIMPLEX
        if self.alert:
            color = (112, 87, 212)
        elif self.status == 'match':
            color = (90, 160, 90)
        else:
            color = (180, 170, 150)
        if zone is not None:
            pts = np.array([[int(p[0] * width), int(p[1] * height)] for p in zone['polygon']], dtype=np.int32)
            tint = overlay.copy()
            cv2.fillPoly(tint, [pts], color)
            cv2.addWeighted(tint, 0.18, overlay, 0.82, 0, overlay)
            cv2.polylines(overlay, [pts], True, color, thick + 1)
            x, y, _w, _h = cv2.boundingRect(pts)
            self._paint(overlay, f"{MOCK_CAKE_ORDER['table']}  order {cake_phrase(MOCK_CAKE_ORDER['quantity'])}", x + 8, y + 36, (245, 245, 242), scale, thick, font)
        for index, cake in enumerate(cakes, start=1):
            x1, y1, x2, y2 = [int(v) for v in cake['bbox']]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (80, 180, 255), thick)
            self._paint(overlay, f'Cake {index}', x1, max(28, y1 - 8), (80, 180, 255), scale * 0.85, thick, font)
        banner = self.message if zone is not None else 'Table 1 is not drawn on the close camera.'
        self._paint(overlay, banner[:110], 16, 48, (255, 255, 255), scale, thick, font)
        ok, buf = cv2.imencode('.jpg', overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if ok:
            self.jpeg = buf.tobytes()

    def _paint(self, image, text, x, y, color, scale, thick, font):
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        y = max(th + 10, int(y))
        x = max(0, int(x))
        cv2.rectangle(image, (x, y - th - 10), (x + tw + 14, y + 10), (32, 30, 30), -1)
        cv2.putText(image, text, (x + 7, y), font, scale, color, thick, cv2.LINE_AA)

    def report(self):
        ordered = int(MOCK_CAKE_ORDER['quantity'])
        return {
            'app': "Harley's cake orders",
            'order_no': MOCK_CAKE_ORDER['order_no'],
            'table': MOCK_CAKE_ORDER['table'],
            'camera_id': MOCK_CAKE_ORDER['camera_id'],
            'camera_name': 'Customer Seating Area Close',
            'item': MOCK_CAKE_ORDER['item'],
            'ordered': ordered,
            'served': self.seen,
            'status': self.status,
            'alert': self.alert,
            'message': self.message,
            'model_ready': self.engine.vision.cake is not None,
            'checked_at': ist_stamp(self.checked_at) if self.checked_at else None,
            'alerts': list(self.alerts),
        }


class Engine:
    def __init__(self):
        self.store = Store(DB_PATH)
        self.vision = Vision()
        self.book = CustomerBook(str(ROOT / 'customers.db'))
        self.cameras = {}
        self.lock = threading.Lock()
        self.running = True
        for cam in self.store.cameras():
            runtime = CameraRuntime(cam, self.store)
            runtime.grabber.start()
            self.cameras[cam['id']] = runtime
        self.thread = threading.Thread(target=self._loop, daemon=True, name='seating-analyze')
        self.thread.start()
        self.cake_watch = CakeWatch(self)

    def _loop(self):
        while self.running:
            started = time.time()
            for runtime in list(self.cameras.values()):
                frame = runtime.grabber.latest()
                if frame is None:
                    continue
                try:
                    self._process(runtime, frame)
                except Exception as exc:
                    print(f'Seating analysis error on {runtime.camera["id"]}: {exc}', flush=True)
            elapsed = time.time() - started
            if elapsed < INFER_GAP_SEC:
                time.sleep(INFER_GAP_SEC - elapsed)

    def _process(self, runtime, frame):
        now = time.time()
        height, width = frame.shape[:2]
        detections = self.vision.detect(frame)
        self._update_tracks(runtime, detections, now)
        zones = [z for z in self.store.zones(runtime.camera['id']) if z['enabled'] and len(z['polygon']) >= 3]
        self._update_tables(runtime, zones, width, height, now)
        self._note_customers(runtime, frame, now)
        self._draw(runtime, frame, zones, width, height, now)

    def _update_tracks(self, runtime, detections, now):
        used = set()
        for det in detections:
            bbox = det['bbox']
            best = None
            best_iou = 0.28
            for track in runtime.tracks:
                if track['id'] in used:
                    continue
                score = iou(track['bbox'], bbox)
                if score > best_iou:
                    best, best_iou = track, score
            cx = (bbox[0] + bbox[2]) * 0.5
            cy = (bbox[1] + bbox[3]) * 0.5
            if best is None:
                best = {
                    'id': runtime.next_id,
                    'bbox': bbox,
                    'anchor': (cx, cy),
                    'anchor_at': now,
                    'still': False,
                    'seat_since': None,
                    'seat_zone': None,
                    'seated': False,
                    'sitting': False,
                    'stand_since': None,
                    'outside_since': None,
                    'is_staff': False,
                    'staff_id': None,
                    'staff_name': None,
                    'staff_candidate': None,
                    'staff_hits': 0,
                    'face_attempts': 0,
                    'last_face': 0.0,
                    'last_guest_check': 0.0,
                    'customer_id': None,
                    'customer_code': None,
                    'guest_candidate': None,
                    'guest_hits': 0,
                    'guest_emb': None,
                    'guest_photo': '',
                    'skip_guest': False,
                    'last_seen': now,
                    'pose': None,
                }
                runtime.next_id += 1
                runtime.tracks.append(best)
            else:
                moved = ((cx - best['anchor'][0]) ** 2 + (cy - best['anchor'][1]) ** 2) ** 0.5
                box_h = max(40.0, bbox[3] - bbox[1])
                if moved > max(STILL_PX, box_h * 0.28):
                    best['anchor'] = (cx, cy)
                    best['anchor_at'] = now
                    best['still'] = False
                else:
                    best['still'] = (now - best['anchor_at']) >= 0.8
            best['bbox'] = bbox
            best['last_seen'] = now
            best['pose'] = det
            best['sitting'] = looks_seated(det, bbox)
            used.add(best['id'])
        runtime.tracks = [track for track in runtime.tracks if now - track['last_seen'] <= 8.0]
        runtime.persons = sum(1 for track in runtime.tracks if now - track['last_seen'] <= 1.0)
        runtime.staff = 0

    def _identify_staff(self, runtime, frame, now):
        self.vision.refresh_gallery()
        candidates = [
            track for track in runtime.tracks
            if not track['is_staff'] and now - track['last_face'] > 1.6
        ]
        candidates.sort(key=lambda track: (track['bbox'][2] - track['bbox'][0]) * (track['bbox'][3] - track['bbox'][1]), reverse=True)
        for track in candidates[:2]:
            track['last_face'] = now
            track['face_attempts'] += 1
            emp_id, name, score = self.vision.match_employee(frame, track['bbox'])
            track['uniform'] = looks_like_uniform(frame, track['bbox'])
            track['staff_score'] = float(score or 0)
            if emp_id and score >= FACE_SIM:
                if track.get('staff_candidate') == emp_id:
                    track['staff_hits'] = int(track.get('staff_hits', 0)) + 1
                else:
                    track['staff_candidate'] = emp_id
                    track['staff_hits'] = 1
                    track['staff_name'] = name
                if track['staff_hits'] >= 2:
                    track['is_staff'] = True
                    track['staff_id'] = emp_id
                    track['staff_name'] = name
                    track['seated'] = False
                    track['seat_since'] = None
            elif 0.0 < score < 0.36:
                track['staff_candidate'] = None
                track['staff_hits'] = 0

    def _update_tables(self, runtime, zones, width, height, now):
        settings = self.store.settings()
        live_ids = {zone['id'] for zone in zones}
        for zone_id in list(runtime.zones):
            if zone_id not in live_ids and runtime.zones[zone_id].get('session_id'):
                self.store.close_session(runtime.zones[zone_id]['session_id'], 'completed', now)
                runtime.zones.pop(zone_id, None)

        present = [track for track in runtime.tracks if now - track['last_seen'] <= 1.0]
        for track in present:
            holding = [
                zone for zone in zones
                if person_at_zone(track['bbox'], zone['polygon'], width, height)
            ]
            if not holding:
                track['inside_zone'] = None
                if track['seated']:
                    if track['outside_since'] is None:
                        track['outside_since'] = now
                    if now - track['outside_since'] > 1.5:
                        track['seated'] = False
                        track['seat_since'] = None
                        track['seat_zone'] = None
                else:
                    track['seat_since'] = None
                    track['seat_zone'] = None
                continue
            track['outside_since'] = None
            zone = min(holding, key=lambda item: poly_area(item['polygon']))
            track['inside_zone'] = zone['id']
            # Anyone sitting in the table zone is a customer. Face photos are not used.
            if track['still'] or track.get('sitting'):
                if track['seat_zone'] != zone['id']:
                    track['seat_zone'] = zone['id']
                    track['seat_since'] = now
                    track['seated'] = False
                elif track['seat_since'] and now - track['seat_since'] >= SEAT_CONFIRM_SEC:
                    if not track['seated']:
                        track['seated'] = True
                        track['seated_at'] = now
            elif not track['seated']:
                track['seat_since'] = None
        for track in runtime.tracks:
            if track not in present:
                track['inside_zone'] = None

        for zone in zones:
            rt = runtime.zone_runtime(zone['id'])
            customers = [track for track in present if track.get('inside_zone') == zone['id']]
            seated = [track for track in customers if track['seated'] and track.get('seat_zone') == zone['id']]
            rt['customer_ids'] = {track['id'] for track in seated}

            if seated:
                rt['empty_since'] = None
                if rt['session_id'] is None:
                    seated_at = min(track.get('seated_at') or now for track in seated)
                    rt['session_id'] = self.store.open_session(zone['id'], runtime.camera['id'], zone['name'], seated_at)
                    rt['seated_at'] = seated_at
                    rt['attended_at'] = None
                    rt['status'] = 'waiting'
                    rt['staff_still_since'] = None
                    rt['had_real_customer'] = True
                rt['state'] = 'WAITING_FOR_STAFF'
            elif customers:
                rt['empty_since'] = None
                if rt['session_id']:
                    rt['state'] = 'WAITING_FOR_STAFF'
                else:
                    rt['state'] = 'SEATED_PENDING' if any(track.get('seat_since') for track in customers) else 'CUSTOMER_DETECTED'
            else:
                self._empty_zone(runtime, rt, [], [], now)

            if rt['state'] == 'WAITING_FOR_STAFF' and rt['seated_at']:
                elapsed = now - rt['seated_at']
                if elapsed >= settings['yellow_seconds']:
                    rt['level'] = 'red'
                elif elapsed >= settings['green_seconds']:
                    rt['level'] = 'yellow'
                else:
                    rt['level'] = 'green'
            elif rt['state'] in ('STAFF_ATTENDED', 'SERVICE_ACTIVE', 'COMPLETED'):
                rt['level'] = 'attended'
            elif rt['state'] in ('CUSTOMER_DETECTED', 'SEATED_PENDING', 'STAFF_APPROACHING', 'ATTENDANCE_CANDIDATE'):
                rt['level'] = 'pending'
            elif rt['state'] == 'UNATTENDED':
                rt['level'] = 'unattended'
            else:
                rt['level'] = 'idle'

        runtime.zone_view = zones

    def _staff_progress(self, runtime, rt, still_staff, staff_here, now):
        if still_staff:
            if rt['staff_still_since'] is None:
                rt['staff_still_since'] = now
            held = now - rt['staff_still_since']
            if held >= STAFF_STILL_SEC:
                staff = still_staff[0]
                wait_seconds = max(0.0, now - (rt['seated_at'] or now))
                self.store.mark_attended(rt['session_id'], now, wait_seconds, staff['staff_id'], staff['staff_name'])
                rt['attended_at'] = now
                rt['status'] = 'attended'
                rt['staff_id'] = staff['staff_id']
                rt['staff_name'] = staff['staff_name']
                rt['state'] = 'STAFF_ATTENDED'
            elif held >= 2.0:
                rt['state'] = 'ATTENDANCE_CANDIDATE'
            else:
                rt['state'] = 'STAFF_APPROACHING'
        elif staff_here:
            rt['staff_still_since'] = None
            rt['state'] = 'STAFF_APPROACHING'
        else:
            rt['staff_still_since'] = None
            rt['state'] = 'WAITING_FOR_STAFF'

    def _empty_zone(self, runtime, rt, staff_here, still_staff, now):
        if rt['session_id']:
            if rt['attended_at'] is None and staff_here:
                self._staff_progress(runtime, rt, still_staff, staff_here, now)
            if rt['empty_since'] is None:
                rt['empty_since'] = now
            elif now - rt['empty_since'] >= EMPTY_CONFIRM_SEC:
                status = 'completed' if rt['attended_at'] else 'unattended'
                self.store.close_session(rt['session_id'], status, now)
                rt['state'] = 'COMPLETED' if rt['attended_at'] else 'UNATTENDED'
                rt['flash_until'] = now + 4
                self._clear_session(rt)
                return
            if rt['attended_at']:
                rt['state'] = 'SERVICE_ACTIVE'
            else:
                # Nobody is in the zone, so the table is available. The session
                # closes once the empty view has held for a moment.
                rt['state'] = 'AVAILABLE'
        else:
            rt['empty_since'] = None
            rt['staff_still_since'] = None
            if rt.get('flash_until') and now < rt['flash_until']:
                return
            rt['state'] = 'AVAILABLE'
            rt['flash_until'] = None

    def _clear_session(self, rt):
        rt['session_id'] = None
        rt['seated_at'] = None
        rt['attended_at'] = None
        rt['status'] = None
        rt['staff_id'] = None
        rt['staff_name'] = None
        rt['staff_still_since'] = None
        rt['customer_ids'] = set()
        rt['had_real_customer'] = False

    def _note_customers(self, runtime, frame, now):
        """Remember a face in the shared guest book. This does not change table status."""
        present = [
            track for track in runtime.tracks
            if now - track['last_seen'] <= 1.0 and not track.get('skip_guest')
        ]
        camera_id = runtime.camera['id']
        place = runtime.camera.get('name') or camera_id
        for track in present:
            if track.get('customer_id') and now - track.get('last_touch', 0) >= 2:
                self.book.touch(track['customer_id'], camera_id, place)
                track['last_touch'] = now
        if now - runtime.last_face_track < 2.0:
            return
        unknown = [track for track in present if not track.get('customer_id')]
        known = [track for track in present if track.get('customer_id') and now - track.get('last_guest_check', 0) >= 8]
        pool = unknown or known
        if not pool:
            runtime.last_face_track = now
            return
        pool.sort(key=lambda track: (track['bbox'][2] - track['bbox'][0]) * (track['bbox'][3] - track['bbox'][1]), reverse=True)
        track = pool[0]
        runtime.last_face_track = now
        track['last_guest_check'] = now
        self.vision.refresh_gallery()
        emb, photo = self.vision.embed_face(frame, track['bbox'], clear_only=True)
        if emb is None:
            return
        if self.vision.staff_score(emb) >= FACE_SIM:
            track['skip_guest'] = True
            return
        if self.vision.staff_score(emb) >= 0.40:
            return
        consider(track, emb, photo, camera_id, place, self.book)

    def _draw(self, runtime, frame, zones, width, height, now):
        ok_raw, raw_buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok_raw:
            runtime.raw_jpeg = raw_buf.tobytes()
        overlay = frame.copy()
        scale = max(0.9, width / 1500.0)
        thick = max(2, width // 700)
        font = cv2.FONT_HERSHEY_SIMPLEX

        def paint(text, x, y, color):
            (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
            y = max(th + 10, int(y))
            x = max(0, int(x))
            cv2.rectangle(overlay, (x, y - th - 10), (x + tw + 14, y + 10), (32, 30, 30), -1)
            cv2.putText(overlay, text, (x + 7, y), font, scale, color, thick, cv2.LINE_AA)

        for zone in zones:
            rt = runtime.zone_runtime(zone['id'])
            color = self._zone_color(rt, now)
            pts = np.array([[int(p[0] * width), int(p[1] * height)] for p in zone['polygon']], dtype=np.int32)
            tint = overlay.copy()
            cv2.fillPoly(tint, [pts], color)
            cv2.addWeighted(tint, 0.22, overlay, 0.78, 0, overlay)
            cv2.polylines(overlay, [pts], True, color, thick + 1)
            elapsed = 0
            if rt.get('seated_at') and rt.get('session_id'):
                end = rt['attended_at'] or now
                elapsed = max(0, int(end - rt['seated_at']))
            label = zone['name']
            if rt.get('session_id') and rt.get('seated_at') and rt.get('state') == 'WAITING_FOR_STAFF':
                label = f"{zone['name']}  {elapsed // 60:02d}:{elapsed % 60:02d}"
            label = f"{label}  {STATE_LABELS.get(rt.get('state'), '')}"
            x, y, _w, _h = cv2.boundingRect(pts)
            paint(label[:48], x + 8, y + 36, (245, 245, 242))
        for track in runtime.tracks:
            x1, y1, x2, y2 = [int(v) for v in track['bbox']]
            if track['seated']:
                color = (140, 120, 230)
                text = track.get('customer_code') or 'SEATED'
            elif track.get('inside_zone'):
                color = (180, 160, 230)
                text = 'AT TABLE'
            else:
                color = (170, 170, 170)
                text = ''
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thick)
            if text:
                paint(text[:28], x1, y1 - 8, color)
        paint(ist_stamp(now), 16, 42, (245, 245, 242))
        ok, buf = cv2.imencode('.jpg', overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if ok:
            runtime.jpeg = buf.tobytes()
            runtime.jpeg_at = time.time()

    def _zone_color(self, rt, now):
        settings = self.store.settings()
        state = rt.get('state')
        if state in ('STAFF_ATTENDED', 'SERVICE_ACTIVE', 'COMPLETED'):
            return (110, 160, 90)
        if state in ('WAITING_FOR_STAFF', 'STAFF_APPROACHING', 'ATTENDANCE_CANDIDATE') and rt.get('seated_at'):
            elapsed = (rt['attended_at'] or now) - rt['seated_at']
            if elapsed >= settings['yellow_seconds']:
                return (112, 87, 212)
            if elapsed >= settings['green_seconds']:
                return (23, 176, 212)
            return (120, 170, 90)
        if state == 'UNATTENDED':
            return (90, 80, 190)
        if state in ('CUSTOMER_DETECTED', 'SEATED_PENDING'):
            return (200, 190, 230)
        return (180, 175, 160)

    def jpeg_for(self, camera_id):
        runtime = self.cameras.get(camera_id)
        if runtime is None:
            return None
        annotated = runtime.jpeg
        annotated_at = getattr(runtime, 'jpeg_at', 0) or 0
        with runtime.grabber.lock:
            preview = runtime.grabber.preview_jpeg
            preview_at = runtime.grabber.preview_at
        if preview and preview_at > annotated_at + 0.4:
            return preview
        return annotated or preview

    def snapshot_for(self, camera_id):
        runtime = self.cameras.get(camera_id)
        if runtime is None:
            return None
        return runtime.raw_jpeg or runtime.jpeg

    def state(self):
        now = time.time()
        settings = self.store.settings()
        history = self.store.history(40)
        today = self.store.today_sessions()
        cameras = []
        occupied = 0
        waiting_open = []
        overdue = 0
        for cam in self.store.cameras():
            runtime = self.cameras.get(cam['id'])
            zone_rows = []
            for zone in self.store.zones(cam['id']):
                rt = runtime.zone_runtime(zone['id']) if runtime else {'state': 'AVAILABLE', 'level': 'idle'}
                elapsed = None
                if rt.get('session_id') and rt.get('seated_at') and rt.get('state') == 'WAITING_FOR_STAFF':
                    end = rt['attended_at'] or now
                    elapsed = max(0, int(end - rt['seated_at']))
                    occupied += 1
                    if rt.get('attended_at') is None:
                        waiting_open.append(elapsed)
                        if elapsed >= settings['yellow_seconds']:
                            overdue += 1
                zone_rows.append({
                    'id': zone['id'],
                    'name': zone['name'],
                    'polygon': zone['polygon'],
                    'capacity': zone['capacity'],
                    'enabled': zone['enabled'],
                    'state': rt.get('state') or 'AVAILABLE',
                    'state_label': STATE_LABELS.get(rt.get('state') or 'AVAILABLE', 'Available'),
                    'level': rt.get('level') or 'idle',
                    'elapsed_seconds': elapsed,
                    'staff_name': rt.get('staff_name'),
                })
            cameras.append({
                'id': cam['id'],
                'name': cam['name'],
                'connected': bool(runtime and runtime.grabber.connected),
                'error': None if runtime is None else runtime.grabber.error,
                'persons': 0 if runtime is None else runtime.persons,
                'staff_visible': 0 if runtime is None else runtime.staff,
                'zones': zone_rows,
            })
        served = [row['wait_seconds'] for row in today if row['status'] in ('attended', 'completed') and row['wait_seconds'] is not None]
        unattended_today = sum(1 for row in today if row['status'] == 'unattended')
        return {
            'app': "Harley's Customer Seating",
            'now': ist_stamp(now),
            'green_seconds': settings['green_seconds'],
            'yellow_seconds': settings['yellow_seconds'],
            'staff_ready': self.vision.gallery_matrix is not None,
            'staff_enrolled': len(self.vision.gallery_people),
            'pose_ready': self.vision.pose is not None,
            'kpis': {
                'occupied': occupied,
                'waiting': len(waiting_open),
                'average_wait_seconds': int(sum(waiting_open) / len(waiting_open)) if waiting_open else 0,
                'longest_wait_seconds': max(waiting_open) if waiting_open else 0,
                'overdue': overdue,
                'attended_today': len(served),
                'unattended_today': unattended_today,
                'average_served_seconds': int(sum(served) / len(served)) if served else 0,
            },
            'cameras': cameras,
            'history': [
                {
                    'id': row['id'],
                    'camera_id': row['camera_id'],
                    'zone_name': row['zone_name'],
                    'status': row['status'],
                    'seated_at': ist_stamp(row['seated_at']) if row['seated_at'] else None,
                    'wait_seconds': None if row['wait_seconds'] is None else int(row['wait_seconds']),
                    'staff_name': row['staff_name'],
                }
                for row in history
                if row['status'] != 'cancelled'
            ],
        }


ENGINE = None
HUB = None


def _cash_frame(camera):
    import urllib.request
    url = f'http://127.0.0.1:8195/api/customer-camera/{camera}.jpg'
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            return resp.read()
    except Exception:
        return None
INDEX_PATH = ROOT / 'index.html'
CUSTOMERS_PATH = ROOT / 'customers.html'
ORDERS_PATH = ROOT / 'orders.html'


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        if args and len(args) > 1 and str(args[1]) not in ('200', '204'):
            print(f'[seating] {self.address_string()} {fmt % args}', flush=True)

    def _send(self, code, body, content_type='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self):
        length = int(self.headers.get('Content-Length', '0') or 0)
        if length <= 0 or length > 2_000_000:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode('utf-8'))
        except Exception:
            return {}

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_GET(self):
        path = self.path.split('?', 1)[0]
        if path in ('/', '/index.html'):
            if not INDEX_PATH.exists():
                self._send(500, {'error': 'index.html is missing'})
                return
            self._send(200, INDEX_PATH.read_bytes(), 'text/html; charset=utf-8')
            return
        if path == '/customers':
            if not CUSTOMERS_PATH.exists():
                self._send(500, {'error': 'customers.html is missing'})
                return
            self._send(200, CUSTOMERS_PATH.read_bytes(), 'text/html; charset=utf-8')
            return
        if path == '/orders':
            if not ORDERS_PATH.exists():
                self._send(500, {'error': 'orders.html is missing'})
                return
            self._send(200, ORDERS_PATH.read_bytes(), 'text/html; charset=utf-8')
            return
        if path == '/api/cake-order':
            watch = getattr(ENGINE, 'cake_watch', None)
            if watch is None:
                self._send(503, {'error': 'Cake order check is not ready'})
                return
            self._send(200, watch.report())
            return
        if path == '/api/cake-order.jpg':
            watch = getattr(ENGINE, 'cake_watch', None)
            blob = None if watch is None else watch.jpeg
            if not blob:
                blob = ENGINE.jpeg_for(MOCK_CAKE_ORDER['camera_id'])
            if not blob:
                self._send(404, {'error': 'No frame yet'})
                return
            self._send(200, blob, 'image/jpeg')
            return
        if path.startswith('/api/customer-feed/'):
            camera = path.rsplit('/', 1)[-1].replace('.jpg', '')
            if camera in ('customers_close', 'customers_wide'):
                blob = ENGINE.jpeg_for(camera)
            else:
                blob = _cash_frame(camera)
            if not blob:
                self._send(404, {'error': 'No frame yet'})
                return
            self._send(200, blob, 'image/jpeg')
            return
        if path == '/api/customers':
            try:
                self._send(200, ENGINE.book.report())
            except Exception as exc:
                self._send(500, {'error': str(exc)})
            return
        if path == '/api/health':
            self._send(200, {'status': 'ok', 'app': "Harley's Customer Seating"})
            return
        if path == '/api/state':
            self._send(200, ENGINE.state())
            return
        if path in ('/api/snapshot', '/api/frame.jpg'):
            camera = self._query().get('camera') or 'customers_close'
            blob = ENGINE.snapshot_for(camera) if path == '/api/snapshot' else ENGINE.jpeg_for(camera)
            if not blob:
                self._send(404, {'error': 'No frame yet'})
                return
            self._send(200, blob, 'image/jpeg')
            return
        self._send(404, {'error': 'Not found'})

    def do_POST(self):
        path = self.path.split('?', 1)[0]
        body = self._read_json()
        if path == '/api/zones':
            camera_id = body.get('camera_id')
            name = (body.get('name') or '').strip() or 'Table'
            polygon = body.get('polygon') or []
            if camera_id not in ENGINE.cameras:
                self._send(400, {'error': 'Unknown camera'})
                return
            clean = []
            for point in polygon:
                if not isinstance(point, (list, tuple)) or len(point) < 2:
                    continue
                clean.append([max(0.0, min(1.0, float(point[0]))), max(0.0, min(1.0, float(point[1])))])
            if len(clean) < 3:
                self._send(400, {'error': 'A table zone needs at least 3 points'})
                return
            capacity = int(body.get('capacity') or 4)
            zone_id = ENGINE.store.add_zone(camera_id, name[:40], clean, max(1, min(20, capacity)))
            self._send(200, {'ok': True, 'id': zone_id})
            return
        if path == '/api/settings':
            saved = ENGINE.store.save_settings(body.get('green_seconds', 120), body.get('yellow_seconds', 240))
            self._send(200, {'ok': True, **saved})
            return
        if path == '/api/webrtc':
            camera = body.get('camera') or body.get('stream')
            if camera not in ENGINE.cameras:
                self._send(400, {'error': 'Unknown camera'})
                return
            if HUB is None:
                self._send(500, {'error': 'WebRTC is not available'})
                return
            try:
                answer = HUB.offer(body.get('sdp', ''), lambda cid=camera: ENGINE.jpeg_for(cid))
            except Exception as exc:
                self._send(500, {'error': str(exc)})
                return
            self._send(200, answer)
            return
        self._send(404, {'error': 'Not found'})

    def do_DELETE(self):
        path = self.path.split('?', 1)[0]
        if path.startswith('/api/zones/'):
            try:
                zone_id = int(path.rsplit('/', 1)[-1])
            except ValueError:
                self._send(400, {'error': 'Bad zone id'})
                return
            ENGINE.store.delete_zone(zone_id)
            self._send(200, {'ok': True})
            return
        self._send(404, {'error': 'Not found'})

    def _query(self):
        if '?' not in self.path:
            return {}
        from urllib.parse import parse_qs
        raw = parse_qs(self.path.split('?', 1)[1])
        return {key: values[0] for key, values in raw.items() if values}


def main():
    global ENGINE, HUB
    print("HARLEY'S — CUSTOMER SEATING", flush=True)
    print('Wait starts when a customer stays seated in a table zone.', flush=True)
    print('Anyone seated in a table zone is a customer. An empty table is available.', flush=True)
    ENGINE = Engine()
    try:
        from webrtc_hub import WebRTCHub
        HUB = WebRTCHub()
        print('WebRTC ready.', flush=True)
    except Exception as exc:
        HUB = None
        print(f'Notice: WebRTC unavailable ({exc}). The page will use still frames.', flush=True)
    server = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
    print(f"Harley's Customer Seating listening on http://127.0.0.1:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == '__main__':
    main()
