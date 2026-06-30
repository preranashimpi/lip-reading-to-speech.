"""
preprocessing/sequence_utils.py
---------------------------------
Utilities for turning a series of raw lip-crop frames into a normalized
tensor sequence that the model expects, and a rolling buffer class for
live webcam use.
"""

import numpy as np
from collections import deque

import config
from utils.logger import get_logger

logger = get_logger(__name__)


def normalize_frame(gray_frame: np.ndarray) -> np.ndarray:
    """
    Normalize a single grayscale lip-crop frame to float32 in [0, 1],
    then mean/std standardize (helps CNN convergence).
    """
    frame = gray_frame.astype(np.float32) / 255.0
    mean = frame.mean()
    std = frame.std() + 1e-6
    return (frame - mean) / std


def frames_to_tensor(frame_list):
    """
    Convert a list of HxW grayscale frames into a normalized numpy array
    shaped (T, C, H, W) ready to be converted to a torch tensor.
    """
    processed = [normalize_frame(f) for f in frame_list]
    arr = np.stack(processed, axis=0)          # (T, H, W)
    arr = np.expand_dims(arr, axis=1)           # (T, C=1, H, W)
    return arr.astype(np.float32)


def pad_or_trim_sequence(frame_list, target_len=config.SEQUENCE_LENGTH):
    """
    Ensure a sequence of frames has exactly `target_len` frames by
    either trimming the end or padding with the last available frame
    (padding with repeats avoids injecting black/blank frames that
    would confuse the CTC decoder).
    """
    if len(frame_list) == 0:
        blank = np.zeros((config.LIP_IMG_HEIGHT, config.LIP_IMG_WIDTH), dtype=np.uint8)
        return [blank] * target_len

    if len(frame_list) > target_len:
        return frame_list[:target_len]
    elif len(frame_list) < target_len:
        pad_count = target_len - len(frame_list)
        return frame_list + [frame_list[-1]] * pad_count
    return frame_list


class RollingLipBuffer:
    """
    Maintains a fixed-size rolling window of the most recent lip-crop
    frames captured from the webcam, used to build a sequence for
    real-time inference without needing the user to "stop" recording.
    """

    def __init__(self, maxlen=config.SEQUENCE_LENGTH):
        self.buffer = deque(maxlen=maxlen)
        self.maxlen = maxlen

    def add(self, lip_crop_frame: np.ndarray):
        self.buffer.append(lip_crop_frame)

    def is_full(self) -> bool:
        return len(self.buffer) == self.maxlen

    def get_sequence_tensor(self):
        """Return current buffer as a (T, C, H, W) normalized array, padding if needed."""
        frames = pad_or_trim_sequence(list(self.buffer), self.maxlen)
        return frames_to_tensor(frames)

    def clear(self):
        self.buffer.clear()

    def __len__(self):
        return len(self.buffer)
