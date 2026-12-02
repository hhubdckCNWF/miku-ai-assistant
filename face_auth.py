import json
import os
import uuid
from datetime import datetime

import cv2
import numpy as np

from backend.security.face_database_manager import FaceDatabaseManager
from backend.security.face_engine import FaceEngine


class FaceAuth:

    # =========================================================
    # FACE AUTHENTICATION SETTINGS
    # =========================================================

    VERIFIED_THRESHOLD = 0.65

# A verified identity can start appearance
# evolution only when the primary appearance
# is below this value.
    EVOLUTION_THRESHOLD = 0.80

# Candidate must remain very similar to
# its previous observations.
    CANDIDATE_SIMILARITY = 0.90

# Independent observations required.
    CANDIDATE_CONFIRMATIONS = 3

# Minimum seconds between independent
# candidate confirmations.
    CANDIDATE_CONFIRMATION_INTERVAL = 2.0

# Never learn an appearance if it is too
# different from the enrolled identity.
    APPEARANCE_SIMILARITY_THRESHOLD = 0.70

    EMBEDDING_DIMENSION = 512

# Maximum permanent learned appearances.
    MAX_APPEARANCE_EMBEDDINGS = 10

# Best identity must beat second-best
# identity by at least this margin.
    VERIFICATION_MARGIN = 0.05

# Similarity above this value is suspiciously close for two
# separately enrolled identities.
    DUPLICATE_IDENTITY_THRESHOLD = 0.90

    def __init__(self):

        # -----------------------------------------------------
        # File location
        # -----------------------------------------------------

        self.file_path = os.path.join(
            os.path.dirname(__file__),
            "faces.json"
        )

        # -----------------------------------------------------
        # Engines
        # -----------------------------------------------------

        self.database = FaceDatabaseManager()
        self.engine = FaceEngine()

        # -----------------------------------------------------
        # Face Evolution
        # -----------------------------------------------------

        self.appearance_learning_enabled = True

        self.appearance_confirmation_required = (
            self.CANDIDATE_CONFIRMATIONS
        )

        self.appearance_similarity_threshold = (
            self.APPEARANCE_SIMILARITY_THRESHOLD
        )

        self.max_appearance_embeddings = (
            self.MAX_APPEARANCE_EMBEDDINGS
        )

        # -----------------------------------------------------
        # Load and synchronize face database
        # -----------------------------------------------------

        self.load_faces()
        self.sync_database()
        

        print("Face Auth Loaded")

    # =========================================================
    # LOAD FACES JSON
    # =========================================================

    def load_faces(self):

        if not os.path.exists(self.file_path):

            with open(
                self.file_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    {"faces": []},
                    file,
                    indent=4
                )

        try:

            with open(
                self.file_path,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

        except (
            json.JSONDecodeError,
            OSError
        ):

            print(
                "Warning: Could not read faces.json. "
                "Starting with empty face list."
            )

            data = {"faces": []}

        if not isinstance(
            data,
                dict
        ):

            print(
                "Warning: faces.json root must be an object."
            )

            data = {
                "faces": []
            }

        faces = data.get(
            "faces",
            []
        )

        if not isinstance(
            faces,
            list
        ):

            print(
                "Warning: 'faces' must be a list. "
                "Starting with empty face list."
            )

            faces = []

        self.faces = faces

        # Make old records compatible with
        # the Face Evolution system.
        self._normalize_face_records()

    # =========================================================
    # NORMALIZE EXISTING FACE RECORDS
    # =========================================================
    def _normalize_face_records(self):

        valid_faces = []

        for face in self.faces:

            if not isinstance(
                face,
                dict
            ):
                continue

            # -------------------------------------------------
            # Default fields
            # -------------------------------------------------

            if "appearance_embeddings" not in face:
                face["appearance_embeddings"] = []

            if "appearance_candidates" not in face:
                face["appearance_candidates"] = []

            if "appearance_version" not in face:
                face["appearance_version"] = 1

            if "confidence" not in face:
                face["confidence"] = 0

            if "active" not in face:
                face["active"] = True

            if "last_verified" not in face:
                face["last_verified"] = None

            if "last_appearance_update" not in face:
                face["last_appearance_update"] = None

            # -------------------------------------------------
            # Validate primary embedding
            # -------------------------------------------------

            embedding = face.get(
                "embedding"
            )

            normalized = self.normalize_embedding(
                embedding
            )

            if normalized is not None:

                embedding_array = np.asarray(
                    normalized,
                    dtype=np.float32
                )

                if embedding_array.size == 512:

                    face[
                        "embedding"
                    ] = normalized

                else:

                    face[
                        "embedding"
                    ] = None

            else:

                face[
                    "embedding"
                ] = None

            # -------------------------------------------------
            # Validate permanent appearances
            # -------------------------------------------------

            valid_appearances = []

            for appearance in face.get(
                "appearance_embeddings",
                []
            ):

                normalized_appearance = (
                    self.normalize_embedding(
                        appearance
                    )
                )

                if normalized_appearance is None:
                    continue

                if len(
                    normalized_appearance
                ) != 512:
                    continue

                valid_appearances.append(
                    normalized_appearance
                )

            face[
                "appearance_embeddings"
            ] = valid_appearances

            # -------------------------------------------------
            # Validate candidates
            # -------------------------------------------------

            valid_candidates = []

            for candidate in face.get(
                "appearance_candidates",
                []
            ):

                if not isinstance(
                    candidate,
                    dict
                ):
                    continue

                candidate_embedding = (
                    self.normalize_embedding(
                        candidate.get(
                            "embedding"
                        )
                    )
                )

                if candidate_embedding is None:
                    continue

                if len(
                    candidate_embedding
                ) != 512:
                    continue

                candidate[
                    "embedding"
                ] = candidate_embedding

                if "observations" not in candidate:
                    candidate["observations"] = 1

                if "confirmation_count" not in candidate:
                    candidate["confirmation_count"] = 1

                if "first_seen" not in candidate:
                    candidate["first_seen"] = None

                if "last_seen" not in candidate:
                    candidate["last_seen"] = None

                if "last_confirmation" not in candidate:
                    candidate["last_confirmation"] = (
                        candidate.get(
                            "first_seen"
                        )
                    )

                valid_candidates.append(
                    candidate
                )

            face[
                "appearance_candidates"
            ] = valid_candidates

            valid_faces.append(
                face
            )

        self.faces = valid_faces

    # =========================================================
    # SAVE FACES JSON
    # =========================================================

    def save_faces(self):

        temp_path = self.file_path + ".tmp"

        try:

            with open(
                temp_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    {"faces": self.faces},
                    file,
                    indent=4,
                    ensure_ascii=False
                )

                file.flush()
                os.fsync(file.fileno())

            os.replace(
                temp_path,
                self.file_path
            )

            return True

        except (
            OSError,
            TypeError,
            ValueError
        ) as error:

            print(
                f"Failed to save faces database: {error}"
            )

            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except OSError:
                pass

            return False

    # =========================================================
    # CREATE EMBEDDING
    # =========================================================

    def create_embedding(self, image_path):

        if not image_path:
            return None

        if not os.path.exists(image_path):
            return None

        img = cv2.imread(image_path)

        if img is None:
            return None

        embedding = self.engine.get_embedding_from_frame(
            img
        )

        if embedding is None:
            return None

        return np.asarray(
            embedding,
            dtype=np.float32
        ).tolist()

    # =========================================================
    # NORMALIZE EMBEDDING
    # =========================================================

    def normalize_embedding(self, embedding):

        if embedding is None:
            return None

        try:

            array = np.asarray(
                embedding,
                dtype=np.float32
            )

        except (
            TypeError,
            ValueError
        ):

            return None

        if array.size == 0:
            return None

        if array.ndim != 1:
            return None

        if array.shape[0] != self.EMBEDDING_DIMENSION:
            print(
                f"Invalid embedding dimension: "
                f"{array.shape[0]}. "
                f"Expected: {self.EMBEDDING_DIMENSION}"
            )
            return None

        norm = np.linalg.norm(array)

        if norm <= 0:
            return None

        array = array / norm

        return array.tolist()

    # =========================================================
    # CALCULATE SIMILARITY
    # =========================================================
    #
    # IMPORTANT:
    # This function ALWAYS returns 0.0 - 1.0
    #
    # Example:
    # 0.65 = 65%
    # 0.75 = 75%
    # 0.90 = 90%
    #
    # =========================================================

    def calculate_similarity(
        self,
        embedding_a,
        embedding_b
    ):

        if (
            embedding_a is None
            or embedding_b is None
        ):
            return 0.0

        try:

            vector_a = np.asarray(
                embedding_a,
                dtype=np.float32
            )

            vector_b = np.asarray(
                embedding_b,
                dtype=np.float32
            )

        except (
            TypeError,
            ValueError
        ):

            return 0.0

        if (
            vector_a.size == 0
            or vector_b.size == 0
        ):
            return 0.0

        if vector_a.shape != vector_b.shape:
            return 0.0

        norm_a = np.linalg.norm(vector_a)
        norm_b = np.linalg.norm(vector_b)

        if (
            norm_a <= 0
            or norm_b <= 0
        ):
            return 0.0

        vector_a = vector_a / norm_a
        vector_b = vector_b / norm_b

        similarity = float(
            np.dot(
                vector_a,
                vector_b
            )
        )

        # Internal similarity is always 0.0 - 1.0
        similarity = max(
            0.0,
            min(
                1.0,
                similarity
            )
        )

        return similarity

    # =========================================================
    # INITIALIZE MISSING EMBEDDINGS
    # =========================================================

    def initialize_missing_embeddings(self):

        updated = False

        for face in self.faces:

            if not face.get(
                "active",
                False
            ):
                continue

            if face.get(
                "embedding"
            ) is not None:

                continue

            image_path = face.get(
                "image"
            )

            if not image_path:

                print(
                    f"Skipping {face.get('name')}: "
                    "image path is missing."
                )

                continue

            image_path = os.path.normpath(
                image_path
            )

            if not os.path.isfile(
                image_path
            ):

                print(
                    f"Face image not found for "
                    f"{face.get('name')}: "
                    f"{image_path}"
                )

                continue

            print(
                f"Creating embedding for: "
                f"{face.get('name')}"
            )

            embedding = self.create_embedding(
                image_path
            )

            if embedding is None:

                print(
                    f"Could not create embedding for: "
                    f"{face.get('name')}"
                )

                continue

            normalized = self.normalize_embedding(
                embedding
            )

            if normalized is None:

                print(
                    f"Invalid embedding for: "
                    f"{face.get('name')}"
                )

                continue

            face["embedding"] = normalized

            if "appearance_embeddings" not in face:
                face["appearance_embeddings"] = []

            if "appearance_candidates" not in face:
                face["appearance_candidates"] = []

            if "appearance_version" not in face:
                face["appearance_version"] = 1

            if "last_appearance_update" not in face:
                face["last_appearance_update"] = None

            updated = True

            print(
                f"Embedding created successfully: "
                f"{face.get('name')}"
            )

        if updated:

            self.save_faces()

            print(
                "Missing face embeddings initialized."
            )

        else:

            print(
                "No missing face embeddings were updated."
            )

        return updated

    # =========================================================
    # GET KNOWN APPEARANCES
    # =========================================================

    def get_known_appearances(
        self,
        face
    ):

        appearances = []

        primary = face.get(
            "embedding"
        )

        if primary is not None:
            appearances.append(
                primary
            )

        for embedding in face.get(
            "appearance_embeddings",
            []
        ):

            if embedding is not None:
                appearances.append(
                    embedding
                )

        return appearances

    # =========================================================
    # MATCH APPEARANCE PROFILE
    # =========================================================

    def match_appearance_profile(
        self,
        face,
        current_embedding
    ):

        appearances = self.get_known_appearances(
            face
        )

        if not appearances:
            return 0.0

        highest_similarity = 0.0

        for appearance in appearances:

            similarity = self.calculate_similarity(
                appearance,
                current_embedding
            )

            if similarity > highest_similarity:

                highest_similarity = similarity

        return highest_similarity

    # =========================================================
    # FIND SIMILAR APPEARANCE CANDIDATE
    # =========================================================

    def find_similar_candidate(
        self,
        face,
        current_embedding
    ):

        candidates = face.get(
            "appearance_candidates",
            []
        )

        for candidate in candidates:

            candidate_embedding = candidate.get(
                "embedding"
            )

            if candidate_embedding is None:
                continue

            similarity = self.calculate_similarity(
                candidate_embedding,
                current_embedding
            )

            if (
                similarity
                >= self.CANDIDATE_SIMILARITY
            ):

                return candidate

        return None

    # =========================================================
    # CREATE APPEARANCE CANDIDATE
    # =========================================================

    def create_appearance_candidate(
        self,
        face,
        current_embedding,
        similarity
    ):

        if "appearance_candidates" not in face:

            face[
                "appearance_candidates"
            ] = []

        normalized = self.normalize_embedding(
            current_embedding
        )

        if normalized is None:
            return None

        existing_candidate = self.find_similar_candidate(
            face,
            normalized
        )

        if existing_candidate is not None:
            return existing_candidate

        now = datetime.now().isoformat()

        candidate = {

            "candidate_id": str(
                uuid.uuid4()
            ),

            "embedding": normalized,

            "observations": 1,

            "confirmation_count": 1,

            "best_similarity": float(
                similarity
            ),

            "first_seen": now,

            "last_seen": now,
            "last_confirmation": now
        }

        face[
            "appearance_candidates"
        ].append(
            candidate
        )

        return candidate

        # =========================================================
    # UPDATE APPEARANCE CANDIDATE
    # =========================================================

    def update_appearance_candidate(
        self,
        candidate,
        current_embedding,
        similarity
    ):

        normalized = self.normalize_embedding(
            current_embedding
        )

        if normalized is None:
            return candidate

        now = datetime.now()

        # -----------------------------------------------------
        # Update total observations
        # -----------------------------------------------------

        candidate[
            "observations"
        ] = (
            candidate.get(
                "observations",
                0
            ) + 1
        )

        candidate[
            "last_seen"
        ] = now.isoformat()

        # -----------------------------------------------------
        # Check confirmation interval
        # -----------------------------------------------------

        last_confirmation_text = candidate.get(
            "last_confirmation"
        )

        can_confirm = True

        if last_confirmation_text:

            try:

                last_confirmation = (
                    datetime.fromisoformat(
                        last_confirmation_text
                    )
                )

                elapsed = (
                    now - last_confirmation
                ).total_seconds()

                if (
                    elapsed
                    < self.CANDIDATE_CONFIRMATION_INTERVAL
                ):

                    can_confirm = False

            except ValueError:

                can_confirm = True

        # -----------------------------------------------------
        # Only count independent confirmations
        # -----------------------------------------------------

        if can_confirm:

            candidate[
                "confirmation_count"
            ] = (
                candidate.get(
                    "confirmation_count",
                    0
                ) + 1
            )

            candidate[
                "last_confirmation"
            ] = now.isoformat()

        # -----------------------------------------------------
        # Track best similarity
        # -----------------------------------------------------

        candidate[
            "best_similarity"
        ] = max(
            candidate.get(
                "best_similarity",
                0.0
            ),
            float(similarity)
        )

        # -----------------------------------------------------
        # Slowly adapt candidate embedding
        # -----------------------------------------------------

        old_embedding = (
            self.normalize_embedding(
                candidate.get(
                    "embedding"
                )
            )
        )

        if old_embedding is None:

            candidate[
                "embedding"
            ] = normalized

            return candidate

        old_array = np.asarray(
            old_embedding,
            dtype=np.float32
        )

        current_array = np.asarray(
            normalized,
            dtype=np.float32
        )

        updated = (
            old_array * 0.70
        ) + (
            current_array * 0.30
        )

        norm = np.linalg.norm(
            updated
        )

        if norm > 0:

            updated = updated / norm

            candidate[
                "embedding"
            ] = updated.tolist()

        return candidate

    # =========================================================
    # CONFIRM APPEARANCE CANDIDATE
    # =========================================================
    def confirm_appearance_candidate(
        self,
        face,
        candidate
    ):
        if face is None:
            return False
        if candidate is None:
            return False
        candidate_embedding = candidate.get(
            "embedding"
        )
        if candidate_embedding is None:
            return False
        candidate_embedding = (
            self.normalize_embedding(
                candidate_embedding
            )
        )
        if candidate_embedding is None:
            return False
        # -----------------------------------------------------
        # Ensure appearance list exists
        # -----------------------------------------------------
        if "appearance_embeddings" not in face:
            face[
                "appearance_embeddings"
            ] = []
        appearances = face[
            "appearance_embeddings"
        ]
        # -----------------------------------------------------
        # PRIMARY EMBEDDING DUPLICATE CHECK
        # -----------------------------------------------------
        primary_embedding = face.get(
            "embedding"
        )
        if primary_embedding is not None:
            primary_similarity = (
                self.calculate_similarity(
                    primary_embedding,
                    candidate_embedding
                )
            )
            if (
                primary_similarity
                >= self.CANDIDATE_SIMILARITY
            ):
                if candidate in face.get(
                    "appearance_candidates",
                    []
                ):
                    face[
                        "appearance_candidates"
                    ].remove(
                        candidate
                    )
                return False
        # -----------------------------------------------------
        # PERMANENT APPEARANCE DUPLICATE CHECK
        # -----------------------------------------------------
        for appearance in appearances:
            similarity = (
                self.calculate_similarity(
                    appearance,
                    candidate_embedding
                )
            )
            if (
                similarity
                >= self.CANDIDATE_SIMILARITY
            ):
                if candidate in face.get(
                    "appearance_candidates",
                    []
                ):
                    face[
                        "appearance_candidates"
                    ].remove(
                        candidate
                    )
                return False
        # -----------------------------------------------------
        # Add permanent appearance
        # -----------------------------------------------------
        appearances.append(
            candidate_embedding
        )
        # -----------------------------------------------------
        # Keep database bounded
        # -----------------------------------------------------
        if len(appearances) > (
            self.max_appearance_embeddings
        ):
            appearances.pop(0)
        face[
            "appearance_embeddings"
        ] = appearances
        face[
            "appearance_version"
        ] = (
            face.get(
                "appearance_version",
                1
            ) + 1
        )
        face[
            "last_appearance_update"
        ] = datetime.now().isoformat()
        # -----------------------------------------------------
        # Remove confirmed candidate
        # -----------------------------------------------------
        if candidate in face.get(
            "appearance_candidates",
            []
        ):
            face[
                "appearance_candidates"
            ].remove(
                candidate
            )
        return True

    # =========================================================
    # OBSERVE APPEARANCE
    # =========================================================
    #
    # Flow:
    #
    # Verified identity
    #       ↓
    # Compare with primary appearance
    #       ↓
    # Similarity < evolution threshold
    #       ↓
    # Check existing permanent appearance
    #       ↓
    # Check candidate
    #       ↓
    # Create / Update candidate
    #       ↓
    # 3 confirmations
    #       ↓
    # Permanent appearance
    #
    # =========================================================
    def observe_appearance(
        self,
        face,
        encoding
    ):
        if not self.appearance_learning_enabled:
            return False
        if face is None:
            return False
        if encoding is None:
            return False
        if not face.get(
            "active",
            False
        ):
            return False
        current = self.normalize_embedding(
            encoding
        )
        if current is None:
            return False
        primary_embedding = face.get(
            "embedding"
        )
        if primary_embedding is None:
            return False
        primary_similarity = (
            self.calculate_similarity(
                primary_embedding,
                current
            )
        )
        # -----------------------------------------------------
        # Do not learn something too different
        # from the enrolled identity.
        # -----------------------------------------------------
        if (
            primary_similarity
            < self.appearance_similarity_threshold
        ):
            return False
        if "appearance_embeddings" not in face:
            face[
                "appearance_embeddings"
            ] = []
        if "appearance_candidates" not in face:
            face[
                "appearance_candidates"
            ] = []
        # -----------------------------------------------------
        # Already permanently known?
        # -----------------------------------------------------
        for stored in face[
            "appearance_embeddings"
        ]:
            stored_similarity = (
                self.calculate_similarity(
                    stored,
                    current
                )
            )
            if (
                stored_similarity
                >= self.CANDIDATE_SIMILARITY
            ):
                return False
        # -----------------------------------------------------
        # Find existing candidate
        # -----------------------------------------------------
        candidate = self.find_similar_candidate(
            face,
            current
        )
        # -----------------------------------------------------
        # Update existing candidate
        # -----------------------------------------------------
        if candidate is not None:
            candidate_similarity = (
                self.calculate_similarity(
                    candidate.get(
                        "embedding"
                    ),
                    current
                )
            )
            self.update_appearance_candidate(
                candidate,
                current,
                candidate_similarity
            )
            # -------------------------------------------------
            # Candidate confirmed?
            # -------------------------------------------------
            if (
                candidate.get(
                    "confirmation_count",
                    0
                )
                >= self.appearance_confirmation_required
            ):
                learned = (
                    self.confirm_appearance_candidate(
                        face,
                        candidate
                    )
                )
                self.save_faces()
                return learned
            self.save_faces()
            return False
        # -----------------------------------------------------
        # Create new candidate
        # -----------------------------------------------------
        candidate = self.create_appearance_candidate(
            face,
            current,
            primary_similarity
        )
        if candidate is None:
            return False
        self.save_faces()
        return False

    # =========================================================
    # COMMIT VERIFIED APPEARANCE
    # =========================================================
    def commit_appearance(
        self,
        face,
        encoding
    ):
        """
        Backward-compatible entry point for appearance learning.
        Appearance learning must always pass through the same
        candidate/confirmation flow as normal verification.
        This prevents callers from bypassing confirmation rules.
        """
        return self.observe_appearance(
            face,
            encoding
        )

    def verify_face(
        self,
        encoding
    ):
    # =====================================================
    # INVALID INPUT
    # =====================================================
        if encoding is None:
            return {
                "status": "unknown",
                "confidence": 0,
                "user": None,
                "appearance_match": 0,
                "appearance_learned": False
            }
    # =====================================================
    # NORMALIZE CURRENT EMBEDDING
    # =====================================================
        current = self.normalize_embedding(
            encoding
        )
        if current is None:
            return {
               "status": "unknown",
                "confidence": 0,
                "user": None,
                "appearance_match": 0,
                "appearance_learned": False
            }
    # =====================================================
    # BEST / SECOND-BEST MATCH
    # =====================================================
        best_match = None
        highest_similarity = 0.0
        second_best_match = None
        second_best_similarity = 0.0
    # =====================================================
    # COMPARE WITH ALL ACTIVE IDENTITIES
    # =====================================================
        for face in self.faces:
            if not face.get(
                "active",
                True
            ):
                continue
            if face.get(
                "embedding"
            ) is None:
                continue
            similarity = (
                self.match_appearance_profile(
                    face,
                    current
                )
            )
        # -------------------------------------------------
        # New best match
        # -------------------------------------------------
            if similarity > highest_similarity:
                second_best_similarity = (
                    highest_similarity
                )
                second_best_match = (
                    best_match
                )
                highest_similarity = (
                    similarity
                )
                best_match = face
        # -------------------------------------------------
        # New second-best match
        # -------------------------------------------------
            elif similarity > second_best_similarity:
                second_best_similarity = (
                    similarity
                )
                second_best_match = face
    # =====================================================
    # CONFIDENCE
    # =====================================================
        confidence = int(
            max(
                0.0,
                min(
                    100.0,
                    highest_similarity * 100.0
                )
            )
        )
    # =====================================================
    # UNKNOWN FACE
    # =====================================================
        if (
            best_match is None
            or highest_similarity
            < self.VERIFIED_THRESHOLD
        ):
            return {
                "status": "unknown",
                "confidence": confidence,
                "user": None,
                "appearance_match": confidence,
                "appearance_learned": False
            }
    # =====================================================
    # VERIFICATION MARGIN
    # =====================================================
        verification_margin = (
            highest_similarity
            - second_best_similarity
        )
    # =====================================================
    # AMBIGUOUS IDENTITY
    # =====================================================
        if (
            best_match is not None
            and second_best_match is not None
            and highest_similarity
            >= self.VERIFIED_THRESHOLD
            and verification_margin
            < self.VERIFICATION_MARGIN
        ):
            return {
                "status": "ambiguous",
                "confidence": confidence,
                "user": None,
                "appearance_match": confidence,
                "appearance_learned": False
            }
    # =====================================================
    # VERIFIED IDENTITY
    # =====================================================
        best_match[
            "confidence"
        ] = confidence
        best_match[
            "last_verified"
        ] = datetime.now().isoformat()
    # =====================================================
    # PRIMARY APPEARANCE SIMILARITY
    # =====================================================
        primary_similarity = (
            self.calculate_similarity(
                best_match.get(
                    "embedding"
                ),
                current
            )
        )
        appearance_learned = False

    # =====================================================
    # FACE EVOLUTION
    # =====================================================
    #
    # Only start appearance learning when:
    #
    # 1. Identity is already verified
    # 2. Learning is enabled
    # 3. Current face differs sufficiently
    #    from the primary appearance
    #
    # =====================================================
        if (
            self.appearance_learning_enabled
            and self.APPEARANCE_SIMILARITY_THRESHOLD
            <= primary_similarity
            < self.EVOLUTION_THRESHOLD
        ):
            appearance_learned = (
                self.observe_appearance(
                    best_match,
                    current
                )
            ) 

    # =====================================================
    # FINAL RESULT
    # =====================================================
        return {
            "status": "verified",
           "confidence": confidence,
            "user": best_match,
            # Actual best profile match
            "appearance_match": int(
                highest_similarity * 100
            ),
        # Primary enrolled appearance
            "primary_match": int(
                primary_similarity * 100
            ),
            # Useful for debugging
            "second_best_match": (
                int(
                    second_best_similarity * 100
                )
            ),
            "verification_margin": round(
                verification_margin,
                4
            ),
            "appearance_learned": (
                appearance_learned
            )
        }

    # =========================================================
    # REGISTER FACE
    # =========================================================
    def register_face(
        self,
        user_id,
        name,
        relation,
        role,
        image_path
    ):
        # -----------------------------------------------------
        # Validate required information
        # -----------------------------------------------------
        if not user_id:
            return None
        if not name:
            return None
        if not image_path:
            return None
        if not os.path.isfile(
            os.path.normpath(image_path)
        ):
            print(
                f"Face registration failed: "
                f"image not found: {image_path}"
            )
            return None
        if not user_id:
            raise ValueError(
                "user_id is required."
            )
        if not name:
            raise ValueError(
                "name is required."
            )
        if not image_path:
            raise ValueError(
                "image_path is required."
            )
        # -----------------------------------------------------
        # Validate image path before doing anything else
        # -----------------------------------------------------
        image_path = os.path.normpath(
            image_path
        )
        if not os.path.isfile(
            image_path
        ):
            raise FileNotFoundError(
                f"Face image not found: {image_path}"
            )
        # -----------------------------------------------------
        # Check existing user
        # -----------------------------------------------------
        existing = self.get_user_by_id(
            user_id
        )
        if existing:
            print(
                f"Face already registered: {user_id}"
            )
            return existing
        # -----------------------------------------------------
        # Create embedding
        # -----------------------------------------------------
        embedding = self.create_embedding(
            image_path
        )
        if embedding is None:
            raise ValueError(
                "Could not create face embedding. "
                "Make sure the image contains a valid face."
            )
        # -----------------------------------------------------
        # Normalize embedding
        # -----------------------------------------------------
        normalized = self.normalize_embedding(
            embedding
        )
        if normalized is None:
            raise ValueError(
                "Generated face embedding is invalid."
            )
        # -----------------------------------------------------
        # Validate embedding dimension
        # -----------------------------------------------------
        embedding_array = np.asarray(
            normalized,
            dtype=np.float32
        )
        if embedding_array.ndim != 1:
            raise ValueError(
                "Face embedding must be a 1-dimensional vector."
            )
        if embedding_array.size != 512:
            raise ValueError(
                f"Invalid face embedding dimension: "
                f"{embedding_array.size}. "
                f"Expected 512."
            )

        # -----------------------------------------------------
        # Create face record
        # -----------------------------------------------------
        face = {
            "face_id": str(
                uuid.uuid4()
            ),
            "user_id": user_id,
            "name": name,
            "relation": relation,
            "role": role,
            "image": image_path,
            "embedding": normalized,
            "appearance_embeddings": [],
            "appearance_candidates": [],
            "appearance_version": 1,
            "confidence": 0,
            "active": True,
            "created": datetime.now().isoformat(),
            "last_verified": None,
            "last_appearance_update": None
        }
        # -----------------------------------------------------
        # Add to database
        # -----------------------------------------------------
        self.faces.append(
            face
        )
        # -----------------------------------------------------
        # Save
        # -----------------------------------------------------
        if not self.save_faces():
            # Roll back in-memory insertion if save failed
            self.faces.remove(
                face
            )
            raise OSError(
                "Failed to save registered face."
            )
        print(
            f"Face registered successfully: {name}"
        )
        return face

    # =========================================================
    # FIND USER BY ID
    # =========================================================
    def get_user_by_id(
        self,
        user_id
    ):
        for face in self.faces:
            if face.get(
                "user_id"
            ) == user_id:
                return face
        return None

    # =========================================================
    # FIND USER BY FACE ID
    # =========================================================
    def get_user_by_face(
        self,
        face_id
    ):
        for face in self.faces:
            if face.get(
                "face_id"
            ) == face_id:
                return face
        return None

    # =========================================================
    # DISABLE USER
    # =========================================================
    def disable_user(
        self,
        face_id
    ):
        user = self.get_user_by_face(
            face_id
        )
        if user:
            user[
                "active"
            ] = False
            self.save_faces()
            return True
        return False

    # =========================================================
    # UPDATE CONFIDENCE
    # =========================================================
    def update_confidence(
        self,
        face_id,
        confidence
    ):
        face = self.get_user_by_face(
            face_id
        )
        if face:
            face[
                "confidence"
            ] = confidence
            face[
                "last_verified"
            ] = datetime.now().isoformat()
            self.save_faces()
            return True
        return False

    # =========================================================
    # ANALYZE FACE DATABASE
    # =========================================================
    def analyze_face_database(self):
        report = {
            "total": len(
                self.faces
            ),
            "active": 0,
            "inactive": 0,
            "with_embedding": 0,
            "without_embedding": 0,
            "missing_images": [],
            "duplicate_candidates": []
        }
        active_faces = []
        for face in self.faces:
            if face.get(
                "active",
                False
            ):
                report[
                    "active"
                ] += 1
                active_faces.append(
                    face
                )
            else:
                report[
                    "inactive"
                ] += 1
            if face.get(
                "embedding"
            ) is not None:
                report[
                    "with_embedding"
                ] += 1
            else:
                report[
                    "without_embedding"
                ] += 1
            image_path = face.get(
                "image"
            )
            if (
                not image_path
                or not os.path.isfile(
                    os.path.normpath(
                        image_path
                    )
                )
            ):
                report[
                    "missing_images"
                ].append({
                    "face_id": face.get(
                        "face_id"
                    ),
                    "user_id": face.get(
                        "user_id"
                    ),
                    "name": face.get(
                        "name"
                    ),
                    "image": image_path
                })
        # -----------------------------------------------------
        # Duplicate identity analysis
        # -----------------------------------------------------
        for i in range(
            len(active_faces)
        ):
            face_a = active_faces[i]
            embedding_a = face_a.get(
                "embedding"
            )
            if embedding_a is None:
                continue
            for j in range(
                i + 1,
                len(active_faces)
            ):
                face_b = active_faces[j]
                embedding_b = face_b.get(
                    "embedding"
                )
                if embedding_b is None:
                    continue
                similarity = (
                    self.calculate_similarity(
                        embedding_a,
                        embedding_b
                    )
                )
                if (
                    similarity
                    >= self.DUPLICATE_IDENTITY_THRESHOLD
                ):
                    report[
                        "duplicate_candidates"
                    ].append({
                        "user_a": face_a.get(
                            "user_id"
                        ),
                        "name_a": face_a.get(
                            "name"
                        ),
                        "user_b": face_b.get(
                            "user_id"
                        ),
                        "name_b": face_b.get(
                            "name"
                        ),
                        "similarity": round(
                            similarity,
                            4
                        ),
                        "confidence": int(
                            similarity * 100
                        )
                    })
        return report

    # =========================================================
    # PRINT DATABASE ANALYSIS
    # =========================================================
    def print_database_analysis(self):
        report = (
            self.analyze_face_database()
        )
        print()
        print("=" * 60)
        print("FACE DATABASE ANALYSIS")
        print("=" * 60)
        print(
            f"Total records       : "
            f"{report['total']}"
        )
        print(
            f"Active records      : "
            f"{report['active']}"
        )
        print(
            f"Inactive records    : "
            f"{report['inactive']}"
        )
        print(
            f"With embeddings     : "
            f"{report['with_embedding']}"
        )
        print(
            f"Without embeddings  : "
            f"{report['without_embedding']}"
        )
        print()
        print("-" * 60)
        print("MISSING IMAGES")
        print("-" * 60)
        if not report[
            "missing_images"
        ]:
            print("None")
        else:
            for item in report[
                "missing_images"
            ]:
                print(
                    f"- {item['name']} "
                    f"({item['user_id']})"
                )
                print(
                    f"  {item['image']}"
                )
        print()
        print("-" * 60)
        print("DUPLICATE IDENTITY CANDIDATES")
        print("-" * 60)
        if not report[
            "duplicate_candidates"
        ]:
            print("None found")
        else:
            for item in report[
                "duplicate_candidates"
            ]:
                print(
                    f"- {item['name_a']} "
                    f"<-> "
                    f"{item['name_b']}"
                )
                print(
                    f"  similarity: "
                    f"{item['similarity']}"
                )
                print(
                    f"  confidence: "
                    f"{item['confidence']}%"
                )
        print()
        print("=" * 60)
        return report

    # =========================================================
    # SYNC DATABASE
    # =========================================================
    def sync_database(self):
        images = (
            self.database.get_images_with_role()
        )
        changed = False
        for item in images:
            exists = False

            for face in self.faces:
                item_name = item.get("name")
                item_image = item.get("image")

                if item_name and (
                    face.get("user_id")
                    == item_name
                ):
                    exists = True
                    break

                if item_image and (
                    face.get("image")
                    == item_image
                ):
                    exists = True
                    break
            if exists:
                continue

            item_name = item.get("name")
            item_role = item.get("role")
            item_image = item.get("image")
            if not item_name or not item_image:
                continue

            face_data = {
                "face_id": str(
                    uuid.uuid4()
                ),
                "user_id": item_name,
                "name": item_name,
                "relation": item_role,
                "role": item_role,
                "image": item_image,
                "embedding": None,
                "appearance_embeddings": [],
                "appearance_candidates": [],
                "appearance_version": 1,
                "confidence": 0,
                "active": True,
                "created": datetime.now().isoformat(),
                "last_verified": None,
                "last_appearance_update": None
            }
            self.faces.append(
                face_data
            )
            changed = True
        if changed:
            self.save_faces()

    # =========================================================
    # GET ALL FACES
    # =========================================================
    def get_all_faces(self):
        return self.faces
