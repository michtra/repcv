"""
Pose extraction module using MediaPipe.
Extracts pose landmarks from video frames.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Tuple, Optional
import config


class PoseExtractor:
    """Extracts pose landmarks from video using MediaPipe."""

    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            model_complexity=1
        )

    def extract_from_video(self, video_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Extract pose landmarks from video.

        Args:
            video_path: Path to input video file

        Returns:
            Tuple of (wrist_coords, hip_coords, ankle_coords, timestamps, fps)
            - wrist_coords: (N,) array of average wrist Y coordinates
            - hip_coords: (N,) array of average hip Y coordinates
            - ankle_coords: (N,) array of average ankle Y coordinates
            - timestamps: (N,) array of frame timestamps in seconds
            - fps: Video frame rate

        Raises:
            FileNotFoundError: If video file doesn't exist
            ValueError: If video cannot be opened
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        wrist_data = []
        hip_data = []
        ankle_data = []
        timestamps = []

        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)

            timestamp = frame_idx / fps
            timestamps.append(timestamp)

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark

                wrist_left_y = landmarks[config.WRIST_LEFT_IDX].y
                wrist_right_y = landmarks[config.WRIST_RIGHT_IDX].y
                wrist_avg_y = (wrist_left_y + wrist_right_y) / 2.0

                hip_left_y = landmarks[config.HIP_LEFT_IDX].y
                hip_right_y = landmarks[config.HIP_RIGHT_IDX].y
                hip_avg_y = (hip_left_y + hip_right_y) / 2.0

                ankle_left_y = landmarks[config.ANKLE_LEFT_IDX].y
                ankle_right_y = landmarks[config.ANKLE_RIGHT_IDX].y
                ankle_avg_y = (ankle_left_y + ankle_right_y) / 2.0

                wrist_data.append(wrist_avg_y)
                hip_data.append(hip_avg_y)
                ankle_data.append(ankle_avg_y)
            else:
                if len(wrist_data) > 0:
                    wrist_data.append(wrist_data[-1])
                    hip_data.append(hip_data[-1])
                    ankle_data.append(ankle_data[-1])
                else:
                    wrist_data.append(np.nan)
                    hip_data.append(np.nan)
                    ankle_data.append(np.nan)

            frame_idx += 1

        cap.release()

        wrist_coords = np.array(wrist_data)
        hip_coords = np.array(hip_data)
        ankle_coords = np.array(ankle_data)
        timestamps = np.array(timestamps)

        wrist_coords = self._forward_fill_nan(wrist_coords)
        hip_coords = self._forward_fill_nan(hip_coords)
        ankle_coords = self._forward_fill_nan(ankle_coords)

        return wrist_coords, hip_coords, ankle_coords, timestamps, fps

    def _forward_fill_nan(self, arr: np.ndarray) -> np.ndarray:
        mask = np.isnan(arr)
        if not mask.any():
            return arr

        valid_idx = np.where(~mask)[0]
        if len(valid_idx) == 0:
            return np.full_like(arr, 0.5)

        arr_filled = arr.copy()
        for i in range(len(arr)):
            if mask[i]:
                prev_valid = valid_idx[valid_idx < i]
                if len(prev_valid) > 0:
                    arr_filled[i] = arr[prev_valid[-1]]
                else:
                    next_valid = valid_idx[valid_idx > i]
                    if len(next_valid) > 0:
                        arr_filled[i] = arr[next_valid[0]]
                    else:
                        arr_filled[i] = 0.5

        return arr_filled

    def __del__(self):
        """Cleanup MediaPipe resources."""
        if hasattr(self, 'pose'):
            self.pose.close()
