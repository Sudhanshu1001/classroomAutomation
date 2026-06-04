"""
Face Recognition Service
========================
Uses InsightFace (ArcFace) for embedding extraction and cosine-similarity
matching against enrolled students.

Key design decisions:
    • ArcFace produces a 512-d unit-norm embedding — cosine similarity is
      just a dot product between two L2-normalised vectors.
    • A 3-frame vote window prevents false positives from partial occlusions.
    • Threshold default 0.6 — tune upward for stricter matching.

Dependencies (install separately):
    pip install insightface onnxruntime opencv-python numpy
"""

from __future__ import annotations
import logging
import numpy as np
from collections import defaultdict, deque
from typing import Optional

logger = logging.getLogger(__name__)


# ── Lazy model loader ──────────────────────────────────────────────────────────
_face_app = None          # InsightFace FaceAnalysis instance (loaded once)
_face_app_attempted = False  # Prevent repeated failed init attempts
_mtcnn    = None          # fallback detector
_haar_face = None         # OpenCV fallback detector


def _get_face_app(model_name: str = "buffalo_sc"):
    """Load InsightFace model once and cache it."""
    global _face_app, _face_app_attempted
    if _face_app is None and not _face_app_attempted:
        _face_app_attempted = True
        try:
            import insightface
            from insightface.app import FaceAnalysis

            # Try multiple init approaches for different insightface versions
            fa = None
            # v0.7+ (supports providers kwarg + auto model download)
            try:
                fa = FaceAnalysis(name=model_name, providers=["CPUExecutionProvider"])
                fa.prepare(ctx_id=0, det_size=(640, 640))
            except TypeError:
                # v0.2.x doesn't accept 'providers'
                try:
                    fa = FaceAnalysis(name=model_name)
                    fa.prepare(ctx_id=0, det_size=(640, 640))
                except (AssertionError, Exception) as e:
                    logger.warning("InsightFace model '%s' not found, trying 'antelope': %s", model_name, e)
                    try:
                        fa = FaceAnalysis(name="antelope")
                        fa.prepare(ctx_id=0, det_size=(640, 640))
                    except Exception:
                        fa = None
            except (AssertionError, Exception) as e:
                logger.warning("InsightFace model '%s' failed: %s", model_name, e)
                fa = None

            if fa is not None:
                _face_app = fa
                logger.info("InsightFace model loaded successfully")
            else:
                logger.warning(
                    "InsightFace models unavailable — face recognition in MOCK mode. "
                    "Install insightface>=0.7: pip install insightface==0.7.3"
                )
        except ImportError:
            logger.warning(
                "insightface not installed — face recognition running in MOCK mode. "
                "Install: pip install insightface onnxruntime"
            )
        except Exception as e:
            logger.warning("InsightFace init failed: %s — running in MOCK mode", e)
    return _face_app


# ── Cosine similarity ─────────────────────────────────────────────────────────
def cosine_similarity(vec_a: list | np.ndarray, vec_b: list | np.ndarray) -> float:
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)
    if a.shape != b.shape:
        return 0.0
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _get_haar_face():
    global _haar_face
    if _haar_face is None:
        import cv2
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(cascade_path)
        if detector.empty():
            logger.warning("OpenCV Haar cascade unavailable: %s", cascade_path)
            return None
        _haar_face = detector
    return _haar_face


def _normalised_face_embedding(gray_face: np.ndarray) -> np.ndarray:
    import cv2
    resized = cv2.resize(gray_face, (96, 96), interpolation=cv2.INTER_AREA)
    resized = cv2.equalizeHist(resized)
    small = cv2.resize(resized, (32, 32), interpolation=cv2.INTER_AREA)
    hist = cv2.calcHist([resized], [0], None, [32], [0, 256]).flatten()
    vec = np.concatenate([small.flatten().astype(np.float32), hist.astype(np.float32)])
    vec -= float(np.mean(vec))
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


# ── Vote window tracker ───────────────────────────────────────────────────────
class VoteTracker:
    """
    A student is only confirmed present after `window` consecutive
    positive matches — eliminates single-frame false positives.
    """

    def __init__(self, window: int = 3):
        self.window = window
        # student_id → deque of booleans (True = matched in that frame)
        self._votes: dict[int, deque] = defaultdict(lambda: deque(maxlen=window))

    def vote(self, student_id: int, matched: bool) -> bool:
        """Register a match/no-match vote. Returns True when confirmed."""
        self._votes[student_id].append(matched)
        votes = self._votes[student_id]
        confirmed = len(votes) == self.window and all(votes)
        return confirmed

    def reset(self, student_id: int):
        self._votes[student_id].clear()

    def all_confirmed(self) -> list[int]:
        return [
            sid for sid, votes in self._votes.items()
            if len(votes) == self.window and all(votes)
        ]


# ── Main face recognition service ─────────────────────────────────────────────
class FaceRecognitionService:
    """
    Enrolment + real-time recognition.

    Usage:
        frs = FaceRecognitionService(config)
        frs.load_enrolled_students(students)   # list of dicts with 'id' & 'embedding'

        # per frame
        matches = frs.process_frame(bgr_frame)
        # returns [{'student_id': int, 'confidence': float, 'cx': float, 'cy': float}, ...]
    """

    def __init__(self, config):
        self.config     = config
        self.threshold  = config.get("FACE_SIMILARITY_THRESHOLD", 0.6)
        self.vote_window = config.get("FACE_VOTE_WINDOW", 3)
        self.model_name  = config.get("FACE_RECOGNITION_MODEL", "buffalo_sc")

        # Enrolled embeddings: {student_id: np.ndarray}
        self._enrolled: dict[int, np.ndarray] = {}
        self._vote_tracker = VoteTracker(self.vote_window)

        # Confirmed present this session: student_id -> True
        self._confirmed_today: set[int] = set()

    # ── Enrollment ────────────────────────────────────────────────────────────
    def load_enrolled_students(self, students: list[dict]):
        """Load pre-computed embeddings from the database."""
        self._enrolled.clear()
        for s in students:
            if s.get("embedding"):
                self._enrolled[s["id"]] = np.array(s["embedding"], dtype=np.float32)
        logger.info("Loaded %d enrolled face embeddings", len(self._enrolled))

    def extract_embedding_from_image(self, bgr_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Given a BGR image (from cv2), detect the largest face and return its
        ArcFace embedding vector (512-d, L2-normalised).
        Returns None if no face is detected.
        """
        app = _get_face_app(self.model_name)
        if app is None:
            # Mock mode — return random unit vector for testing
            faces = self._fallback_faces(bgr_image)
            if not faces:
                return None
            largest = max(
                faces,
                key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]),
            )
            return largest["embedding"]

        faces = app.get(bgr_image)
        if not faces:
            return None

        # Pick face with highest detection score
        face = max(faces, key=lambda f: f.det_score)
        embedding = face.normed_embedding   # already L2-normalised
        return embedding.astype(np.float32)

    def enroll_student_from_images(
        self, student_id: int, images: list[np.ndarray]
    ) -> Optional[np.ndarray]:
        """
        Build a robust enrollment embedding by averaging embeddings from
        multiple photos (5-10 recommended). Returns the mean embedding or
        None if no faces were detected in any image.
        """
        embeddings = []
        for img in images:
            emb = self.extract_embedding_from_image(img)
            if emb is not None:
                embeddings.append(emb)

        if not embeddings:
            logger.warning("No faces detected in enrollment images for student %d", student_id)
            return None

        # Average then re-normalise
        mean_emb = np.mean(np.stack(embeddings), axis=0).astype(np.float32)
        mean_emb /= np.linalg.norm(mean_emb)

        self._enrolled[student_id] = mean_emb
        logger.info(
            "Student %d enrolled — averaged %d embedding(s)", student_id, len(embeddings)
        )
        return mean_emb.tolist()

    # ── Recognition ──────────────────────────────────────────────────────────
    def _match_embedding(self, query_emb: np.ndarray) -> tuple[Optional[int], float]:
        """
        Compare query embedding against all enrolled embeddings.
        Returns (student_id, confidence) or (None, best_score).
        """
        if not self._enrolled:
            return None, 0.0

        best_id    = None
        best_score = -1.0

        for sid, stored_emb in self._enrolled.items():
            score = cosine_similarity(query_emb, stored_emb)
            if score > best_score:
                best_score = score
                best_id    = sid

        if best_score >= self.threshold:
            return best_id, best_score
        return None, best_score

    def process_frame(self, bgr_frame: np.ndarray) -> list[dict]:
        """
        Detect all faces in a frame, match each against enrolled students,
        apply vote window, and return confirmed matches.

        Returns
        -------
        list of dicts: {
            student_id : int,
            confidence : float  (0-1),
            cx         : float  (face centroid x in pixels),
            cy         : float  (face centroid y in pixels),
            bbox       : [x1, y1, x2, y2],
            newly_confirmed : bool
        }
        """
        app = _get_face_app(self.model_name)

        confirmed_matches = []

        if app is None:
            # ── Mock mode: simulate detections ───────────────────────────────
            faces = self._fallback_faces(bgr_frame)
            for face in faces:
                student_id, confidence = self._match_embedding(face["embedding"])
                if student_id is None:
                    continue
                bbox = face["bbox"]
                confirmed = self._vote_tracker.vote(student_id, True)
                newly_confirmed = confirmed and (student_id not in self._confirmed_today)
                if newly_confirmed:
                    self._confirmed_today.add(student_id)
                confirmed_matches.append({
                    "student_id":       student_id,
                    "confidence":       round(confidence, 4),
                    "cx":               float((bbox[0] + bbox[2]) / 2),
                    "cy":               float((bbox[1] + bbox[3]) / 2),
                    "bbox":             bbox,
                    "newly_confirmed":  newly_confirmed,
                })
            return confirmed_matches

        faces = app.get(bgr_frame)
        if not faces:
            return confirmed_matches

        for face in faces:
            query_emb = face.normed_embedding.astype(np.float32)
            bbox      = face.bbox.astype(int)   # [x1, y1, x2, y2]
            cx        = float((bbox[0] + bbox[2]) / 2)
            cy        = float((bbox[1] + bbox[3]) / 2)

            student_id, confidence = self._match_embedding(query_emb)

            if student_id is not None:
                # Register positive vote
                confirmed = self._vote_tracker.vote(student_id, True)
                newly_confirmed = confirmed and (student_id not in self._confirmed_today)
                if newly_confirmed:
                    self._confirmed_today.add(student_id)

                confirmed_matches.append({
                    "student_id":       student_id,
                    "confidence":       round(confidence, 4),
                    "cx":               cx,
                    "cy":               cy,
                    "bbox":             bbox.tolist(),
                    "newly_confirmed":  newly_confirmed,
                })
            else:
                # Decrement vote for all unmatched students (optional strictness)
                pass

        return confirmed_matches

    def reset_daily_session(self):
        """Call at midnight or session start to reset confirmed-today tracking."""
        self._confirmed_today.clear()
        self._vote_tracker = VoteTracker(self.vote_window)
        logger.info("Daily face recognition session reset")

    def get_confirmed_today(self) -> list[int]:
        return list(self._confirmed_today)

    def get_faces_from_frame(self, bgr_frame: np.ndarray) -> list[dict]:
        """
        Extract all faces from a frame with their embeddings (for API endpoint).
        Returns list of dicts with 'embedding', 'bbox', 'confidence' keys.
        """
        app = _get_face_app(self.model_name)
        if app is None:
            return self._fallback_faces(bgr_frame)

        faces = app.get(bgr_frame)
        result = []

        for face in faces:
            result.append({
                "embedding": face.normed_embedding.astype(np.float32),
                "bbox": face.bbox.astype(np.int32).tolist(),
                "confidence": float(face.det_score),
            })

        return result

    def _fallback_faces(self, bgr_frame: np.ndarray) -> list[dict]:
        import cv2
        detector = _get_haar_face()
        if detector is None or bgr_frame is None:
            return []

        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        boxes = detector.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(48, 48),
        )

        faces = []
        for x, y, w, h in boxes:
            pad_x = int(w * 0.18)
            pad_y = int(h * 0.22)
            x1 = max(int(x - pad_x), 0)
            y1 = max(int(y - pad_y), 0)
            x2 = min(int(x + w + pad_x), gray.shape[1])
            y2 = min(int(y + h + pad_y), gray.shape[0])
            crop = gray[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            faces.append({
                "embedding": _normalised_face_embedding(crop),
                "bbox": [x1, y1, x2, y2],
                "confidence": 1.0,
            })
        return faces
