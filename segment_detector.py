"""
Segment detection module.
Detects active segments using the "Anchor Rule" and groups them.
"""

import numpy as np
from typing import List, Tuple
import config


class SegmentDetector:
    """Detect active workout segments from velocity data."""

    def detect_active_frames(self, wrist_velocity: np.ndarray, hip_velocity: np.ndarray,
                           ankle_velocity: np.ndarray) -> np.ndarray:
        """
        Apply the "Anchor Rule" to detect active frames.

        Anchor Rule:
        - Condition A: Wrist OR hip velocity > threshold (movement detected)
        - Condition B: Ankle velocity < threshold (feet are stationary)
        - Active if (A AND B): person is performing reps
        - Rest if (A AND NOT B): walking/pacing or resting

        Args:
            wrist_velocity: (N,) array of wrist velocities
            hip_velocity: (N,) array of hip velocities
            ankle_velocity: (N,) array of ankle velocities

        Returns:
            (N,) boolean array where True = active frame
        """
        # Wrist and hip activity detection
        wrist_active = wrist_velocity > config.WRIST_ACTIVE_THRESHOLD
        hip_active = hip_velocity > config.HIP_ACTIVE_THRESHOLD

        wrist_minimal = wrist_velocity > (config.WRIST_ACTIVE_THRESHOLD * 0.3)
        movement_detected = wrist_active | (hip_active & wrist_minimal)
        feet_stationary = ankle_velocity < config.STATIONARY_THRESHOLD
        active_frames = movement_detected & feet_stationary

        return active_frames

    def group_segments(self, active_frames: np.ndarray, fps: float) -> np.ndarray:
        """
        Group nearby active segments by merging segments with small gaps.

        Segments less than DILATION_GAP_SECONDS apart will be merged.

        Args:
            active_frames: (N,) boolean array of active frames
            fps: Video frame rate

        Returns:
            (N,) boolean array with grouped segments
        """
        gap_threshold_frames = int(config.DILATION_GAP_SECONDS * fps)

        diff = np.diff(active_frames.astype(int), prepend=0, append=0)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        if len(starts) == 0:
            return active_frames

        grouped = active_frames.copy()

        for i in range(len(starts) - 1):
            segment_end = ends[i]
            next_segment_start = starts[i + 1]
            gap_size = next_segment_start - segment_end

            if gap_size <= gap_threshold_frames:
                grouped[segment_end:next_segment_start] = True

        return grouped

    def add_padding(self, segments: np.ndarray, fps: float) -> np.ndarray:
        """
        Add padding before and after active segments.

        Args:
            segments: (N,) boolean array of segment frames
            fps: Video frame rate

        Returns:
            (N,) boolean array with padding added
        """
        padding_before_frames = int(config.PADDING_BEFORE_SECONDS * fps)
        padding_after_frames = int(config.PADDING_AFTER_SECONDS * fps)

        padded = segments.copy()

        diff = np.diff(segments.astype(int), prepend=0, append=0)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        for start in starts:
            pad_start = max(0, start - padding_before_frames)
            padded[pad_start:start] = True

        for end in ends:
            pad_end = min(len(padded), end + padding_after_frames)
            padded[end:pad_end] = True

        return padded

    def extract_time_segments(self, segments: np.ndarray, timestamps: np.ndarray) -> List[Tuple[float, float]]:
        """
        Extract time segments from boolean segment array.

        Args:
            segments: (N,) boolean array of segment frames
            timestamps: (N,) array of frame timestamps in seconds

        Returns:
            List of (start_time, end_time) tuples in seconds
        """
        diff = np.diff(segments.astype(int), prepend=0, append=0)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        time_segments = []
        for start_idx, end_idx in zip(starts, ends):
            start_time = timestamps[start_idx]
            end_time = timestamps[end_idx - 1] if end_idx > 0 else timestamps[-1]
            time_segments.append((start_time, end_time))

        return time_segments

    def detect_segments(self, wrist_velocity: np.ndarray, hip_velocity: np.ndarray,
                       ankle_velocity: np.ndarray, timestamps: np.ndarray, fps: float) -> List[Tuple[float, float]]:
        """
        Full pipeline: detect active frames, group, add padding, and extract time segments.

        Args:
            wrist_velocity: (N,) array of wrist velocities
            hip_velocity: (N,) array of hip velocities
            ankle_velocity: (N,) array of ankle velocities
            timestamps: (N,) array of frame timestamps
            fps: Video frame rate

        Returns:
            List of (start_time, end_time) tuples
        """
        active_frames = self.detect_active_frames(wrist_velocity, hip_velocity, ankle_velocity)

        if not np.any(active_frames):
            return []

        grouped = self.group_segments(active_frames, fps)
        padded = self.add_padding(grouped, fps)
        time_segments = self.extract_time_segments(padded, timestamps)

        return time_segments
