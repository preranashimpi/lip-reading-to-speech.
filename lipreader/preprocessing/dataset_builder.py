"""
preprocessing/dataset_builder.py
----------------------------------
Turns the raw GRID corpus (videos + .align transcripts) into a cache of
preprocessed training samples that train.py can load quickly, without
re-running MediaPipe face detection on every epoch.

Expected raw layout (standard GRID download):

    dataset/raw/<speaker>/<video_id>.mpg      e.g. dataset/raw/s1/bbaf2n.mpg
    dataset/align/<speaker>/<video_id>.align  e.g. dataset/align/s1/bbaf2n.align

A GRID .align file looks like:

    0     23750  sil
    23750 29500  bin
    29500 34000  blue
    34000 35500  at
    ...
    58500 74500  sil

Each line is (start_time, end_time, word) in GRID's internal time units.
We only need the *word sequence* (dropping silence/pause markers) since
the model is trained with CTC on the full sentence, not per-frame labels.

For each usable video this script produces, under dataset/processed/:
    <sample_id>_frames.npy   -> (SEQUENCE_LENGTH, 1, H, W) float32 tensor
    <sample_id>_label.npy    -> int64 array of character-vocab indices
And appends a row to dataset/processed/manifest.csv describing every
sample, which train.py's Dataset class reads to build its index.

Run from the project root:
    python -m preprocessing.dataset_builder
    python -m preprocessing.dataset_builder --limit 50          # quick test run
    python -m preprocessing.dataset_builder --overwrite          # rebuild cache
"""

import os
import argparse
import glob

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from utils.logger import get_logger
from preprocessing.lip_detector import LipDetector
from preprocessing.sequence_utils import pad_or_trim_sequence, frames_to_tensor

logger = get_logger(__name__)

# Words that mark silence/pause in GRID align files — not part of the spoken sentence.
_NON_SPEECH_TOKENS = {"sil", "sp"}

# Minimum fraction of frames that must have a detected lip region for a
# sample to be considered usable (otherwise the video is too noisy/occluded).
_MIN_DETECTION_RATE = 0.5


class GridAlignParser:
    """Parses a GRID .align file into a clean, lowercase sentence string."""

    @staticmethod
    def parse(align_path: str) -> str:
        words = []
        with open(align_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 3:
                    continue
                _, _, word = parts
                word = word.lower().strip()
                if word and word not in _NON_SPEECH_TOKENS:
                    words.append(word)

        sentence = " ".join(words)
        # Keep only characters present in the model's vocabulary so encode_text
        # never has to silently drop something later.
        allowed = set(config.CHAR_TO_IDX.keys())
        sentence = "".join(ch for ch in sentence if ch in allowed)
        return sentence


def encode_text(text: str) -> np.ndarray:
    """Convert a sentence string into an array of character-vocab indices."""
    return np.array([config.CHAR_TO_IDX[ch] for ch in text if ch in config.CHAR_TO_IDX], dtype=np.int64)


class DatasetBuilder:
    """
    Walks the raw GRID videos + align transcripts, extracts lip-crop
    sequences with LipDetector, and caches (frames_tensor, label) pairs
    to disk as .npy files, plus a manifest.csv index.
    """

    def __init__(self, raw_dir=None, align_dir=None, out_dir=None, overwrite=False):
        self.raw_dir = raw_dir or config.RAW_VIDEO_DIR
        self.align_dir = align_dir or config.ALIGN_DIR
        self.out_dir = out_dir or config.PROCESSED_DIR
        self.overwrite = overwrite
        self.manifest_path = os.path.join(self.out_dir, "manifest.csv")
        os.makedirs(self.out_dir, exist_ok=True)
        self.lip_detector = LipDetector()

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------
    def discover_samples(self):
        """
        Find every raw video that has a matching .align file.

        Returns:
            List of dicts: {sample_id, speaker, video_path, align_path}
        """
        video_paths = sorted(
            glob.glob(os.path.join(self.raw_dir, "**", "*.mpg"), recursive=True)
            + glob.glob(os.path.join(self.raw_dir, "**", "*.mp4"), recursive=True)
        )

        samples = []
        for video_path in video_paths:
            speaker = os.path.basename(os.path.dirname(video_path))
            video_id = os.path.splitext(os.path.basename(video_path))[0]
            align_path = os.path.join(self.align_dir, speaker, f"{video_id}.align")

            if not os.path.isfile(align_path):
                logger.warning("No align file for %s/%s — skipping.", speaker, video_id)
                continue

            samples.append({
                "sample_id": f"{speaker}_{video_id}",
                "speaker": speaker,
                "video_path": video_path,
                "align_path": align_path,
            })

        logger.info("Discovered %d raw video/align pairs under %s", len(samples), self.raw_dir)
        return samples

    # ------------------------------------------------------------------
    # Per-video processing
    # ------------------------------------------------------------------
    def extract_lip_sequence(self, video_path: str):
        """
        Read every frame of a video and run it through LipDetector.

        Returns:
            (lip_frames, detection_rate) where lip_frames is a list of
            grayscale np.ndarray crops (only frames where lips were found).
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Could not open video: {video_path}")

        lip_frames = []
        total_frames = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            total_frames += 1
            result = self.lip_detector.process_frame(frame)
            if result["found"]:
                lip_frames.append(result["lip_crop"])

        cap.release()

        detection_rate = (len(lip_frames) / total_frames) if total_frames > 0 else 0.0
        return lip_frames, detection_rate

    def build_sample(self, sample: dict):
        """
        Process a single sample end-to-end and write its cached .npy files.

        Returns:
            manifest row dict on success, or None if the sample was skipped.
        """
        sample_id = sample["sample_id"]
        frames_path = os.path.join(self.out_dir, f"{sample_id}_frames.npy")
        label_path = os.path.join(self.out_dir, f"{sample_id}_label.npy")

        if not self.overwrite and os.path.isfile(frames_path) and os.path.isfile(label_path):
            text = GridAlignParser.parse(sample["align_path"])
            return {
                "sample_id": sample_id, "speaker": sample["speaker"],
                "frames_path": frames_path, "label_path": label_path,
                "text": text, "num_frames": config.SEQUENCE_LENGTH,
                "label_length": len(text),
            }

        text = GridAlignParser.parse(sample["align_path"])
        if not text:
            logger.warning("Empty transcript for %s — skipping.", sample_id)
            return None

        lip_frames, detection_rate = self.extract_lip_sequence(sample["video_path"])
        if detection_rate < _MIN_DETECTION_RATE:
            logger.warning(
                "Lip detection rate too low for %s (%.0f%%) — skipping.",
                sample_id, detection_rate * 100,
            )
            return None

        padded_frames = pad_or_trim_sequence(lip_frames, config.SEQUENCE_LENGTH)
        frames_tensor = frames_to_tensor(padded_frames)   # (T, 1, H, W) float32
        label = encode_text(text)                          # (L,) int64

        # CTC requires input_length >= label_length; guard against pathological
        # transcripts longer than the frame sequence.
        if len(label) > config.SEQUENCE_LENGTH:
            logger.warning(
                "Label longer than sequence length for %s (%d > %d) — skipping.",
                sample_id, len(label), config.SEQUENCE_LENGTH,
            )
            return None

        np.save(frames_path, frames_tensor)
        np.save(label_path, label)

        return {
            "sample_id": sample_id, "speaker": sample["speaker"],
            "frames_path": frames_path, "label_path": label_path,
            "text": text, "num_frames": config.SEQUENCE_LENGTH,
            "label_length": len(label),
        }

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------
    def build_all(self, limit=None):
        samples = self.discover_samples()
        if limit:
            samples = samples[:limit]

        if not samples:
            logger.error(
                "No raw video/align pairs found. Expected layout: "
                "dataset/raw/<speaker>/<video>.mpg + dataset/align/<speaker>/<video>.align. "
                "See README.md 'Dataset download steps'."
            )
            return pd.DataFrame()

        rows = []
        skipped = 0
        for sample in tqdm(samples, desc="Preprocessing videos"):
            try:
                row = self.build_sample(sample)
                if row is not None:
                    rows.append(row)
                else:
                    skipped += 1
            except Exception as e:
                logger.error("Failed to process %s: %s", sample["sample_id"], e, exc_info=True)
                skipped += 1

        manifest = pd.DataFrame(rows)
        manifest.to_csv(self.manifest_path, index=False)

        logger.info(
            "Dataset build complete: %d samples cached, %d skipped. Manifest: %s",
            len(rows), skipped, self.manifest_path,
        )
        return manifest

    def close(self):
        self.lip_detector.close()


def main():
    parser = argparse.ArgumentParser(description="Preprocess the GRID dataset for LipNet training.")
    parser.add_argument("--raw-dir", default=config.RAW_VIDEO_DIR, help="Directory of raw videos.")
    parser.add_argument("--align-dir", default=config.ALIGN_DIR, help="Directory of .align transcripts.")
    parser.add_argument("--out-dir", default=config.PROCESSED_DIR, help="Where to write cached .npy files.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N samples (quick test).")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess samples even if cached files exist.")
    args = parser.parse_args()

    builder = DatasetBuilder(
        raw_dir=args.raw_dir, align_dir=args.align_dir,
        out_dir=args.out_dir, overwrite=args.overwrite,
    )
    try:
        manifest = builder.build_all(limit=args.limit)
        if not manifest.empty:
            print(manifest.head())
            print(f"\nTotal usable samples: {len(manifest)}")
    finally:
        builder.close()


if __name__ == "__main__":
    main()