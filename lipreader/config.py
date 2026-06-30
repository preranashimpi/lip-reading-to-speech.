"""
config.py
----------
Central configuration for the Lip Reading to Speech project.
Every module imports settings from here instead of hardcoding values,
so the whole pipeline can be tuned from a single place.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RAW_VIDEO_DIR = os.path.join(DATASET_DIR, "raw")
ALIGN_DIR = os.path.join(DATASET_DIR, "align")          # ground-truth transcripts (GRID .align files)
PROCESSED_DIR = os.path.join(DATASET_DIR, "processed")  # cached lip-crop tensors (.npy)

TRAINED_MODEL_DIR = os.path.join(BASE_DIR, "trained_model")
CHECKPOINT_PATH = os.path.join(TRAINED_MODEL_DIR, "lipnet_best.pt")
VOCAB_PATH = os.path.join(TRAINED_MODEL_DIR, "vocab.json")

OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
HISTORY_CSV = os.path.join(OUTPUTS_DIR, "prediction_history.csv")
AUDIO_OUTPUT_DIR = os.path.join(OUTPUTS_DIR, "audio")

LOG_DIR = os.path.join(BASE_DIR, "logs")

for d in [DATASET_DIR, RAW_VIDEO_DIR, ALIGN_DIR, PROCESSED_DIR, TRAINED_MODEL_DIR,
          OUTPUTS_DIR, AUDIO_OUTPUT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# Lip / Face detection (MediaPipe)
# ---------------------------------------------------------------------------
# MediaPipe Face Mesh landmark indices that outline the outer + inner lips.
LIP_LANDMARK_IDS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 308, 324, 318, 402, 317, 14, 87, 178, 88,
    95, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    415, 310, 311, 312, 13, 82, 81, 42, 183, 78
]

FACE_MESH_CONFIG = dict(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Crop size fed into the CNN front-end (height, width) — grayscale, like LipNet.
LIP_IMG_HEIGHT = 50
LIP_IMG_WIDTH = 100
LIP_PADDING_RATIO = 0.4   # extra margin around the tight lip bounding box

# ---------------------------------------------------------------------------
# Sequence settings
# ---------------------------------------------------------------------------
SEQUENCE_LENGTH = 75       # frames per sample (GRID clips are ~75 frames @25fps = 3s)
FRAME_CHANNELS = 1         # grayscale

# ---------------------------------------------------------------------------
# Vocabulary (character-level, CTC-friendly)
# ---------------------------------------------------------------------------
# blank token MUST be index 0 for torch.nn.CTCLoss with blank=0
CHAR_VOCAB = ["<blank>"] + list("abcdefghijklmnopqrstuvwxyz' ") 
CHAR_TO_IDX = {c: i for i, c in enumerate(CHAR_VOCAB)}
IDX_TO_CHAR = {i: c for i, c in enumerate(CHAR_VOCAB)}
VOCAB_SIZE = len(CHAR_VOCAB)
BLANK_IDX = 0

# ---------------------------------------------------------------------------
# Model hyperparameters
# ---------------------------------------------------------------------------
CNN_OUT_CHANNELS = [32, 64, 96]
LSTM_HIDDEN_SIZE = 256
LSTM_NUM_LAYERS = 2
DROPOUT = 0.3

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 4
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
TRAIN_VAL_SPLIT = 0.9
NUM_WORKERS = 2
GRAD_CLIP_NORM = 5.0

# ---------------------------------------------------------------------------
# Inference / runtime
# ---------------------------------------------------------------------------
DEVICE = "cuda"  # auto-falls back to cpu at runtime if unavailable
WEBCAM_INDEX = 0
TARGET_FPS = 25
USE_BEAM_SEARCH = False
BEAM_WIDTH = 10
CONFIDENCE_DECIMALS = 2

# ---------------------------------------------------------------------------
# Text to Speech
# ---------------------------------------------------------------------------
TTS_ENGINE = "gtts"   # options: "gtts", "pyttsx3"
TTS_LANGUAGE = "en"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_FILE = os.path.join(LOG_DIR, "app.log")
