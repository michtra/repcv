"""
Visualization module for debugging.
Creates annotated video with pose landmarks and active/rest indicators.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import List, Tuple
import config


class Visualizer:
    """Create debug visualization video with pose overlay."""

    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

    def create_visualization(self, input_video: str, output_video: str,
                            active_frames: np.ndarray,
                            wrist_velocity: np.ndarray,
                            hip_velocity: np.ndarray,
                            ankle_velocity: np.ndarray):
        """
        Create visualization video with pose landmarks and active/rest overlay.

        Args:
            input_video: Path to input video
            output_video: Path to output visualization video
            active_frames: (N,) boolean array of active frames
            wrist_velocity: (N,) array of wrist velocities
            hip_velocity: (N,) array of hip velocities
            ankle_velocity: (N,) array of ankle velocities
        """
        cap = cv2.VideoCapture(input_video)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_video}")

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        # Initialize MediaPipe Pose
        pose = self.mp_pose.Pose(
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            model_complexity=1
        )

        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            # Draw pose landmarks
            if results.pose_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
                )

            # Determine frame status
            if frame_idx < len(active_frames):
                is_active = active_frames[frame_idx]
                wrist_vel = wrist_velocity[frame_idx] if frame_idx < len(wrist_velocity) else 0
                hip_vel = hip_velocity[frame_idx] if frame_idx < len(hip_velocity) else 0
                ankle_vel = ankle_velocity[frame_idx] if frame_idx < len(ankle_velocity) else 0
            else:
                is_active = False
                wrist_vel = 0
                hip_vel = 0
                ankle_vel = 0

            # Add colored overlay in top-left corner
            overlay_color = (0, 255, 0) if is_active else (0, 0, 255)  # Green for active, Red for rest
            status_text = "ACTIVE" if is_active else "REST"

            # Draw status box
            cv2.rectangle(frame, (10, 10), (250, 140), overlay_color, -1)
            cv2.rectangle(frame, (10, 10), (250, 140), (255, 255, 255), 2)

            # Add text
            cv2.putText(frame, status_text, (20, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(frame, f"Wrist: {wrist_vel:.4f}", (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Hip: {hip_vel:.4f}", (20, 105),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Ankle: {ankle_vel:.4f}", (20, 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Add threshold lines for reference
            cv2.putText(frame, f"Wrist thresh: {config.WRIST_ACTIVE_THRESHOLD:.4f}", (width - 350, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Hip thresh: {config.HIP_ACTIVE_THRESHOLD:.4f}", (width - 350, 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Stationary thresh: {config.STATIONARY_THRESHOLD:.4f}", (width - 350, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()
        pose.close()

    def create_simple_overlay(self, input_video: str, output_video: str, segments: List[Tuple[float, float]]):
        """
        Create simple visualization showing which parts will be kept.

        Args:
            input_video: Path to input video
            output_video: Path to output visualization video
            segments: List of (start_time, end_time) tuples
        """
        cap = cv2.VideoCapture(input_video)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_video}")

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            timestamp = frame_idx / fps

            # Check if frame is in any segment
            is_kept = any(start <= timestamp <= end for start, end in segments)

            # Add overlay
            overlay_color = (0, 255, 0) if is_kept else (128, 128, 128)  # Green for kept, Gray for removed
            status_text = "KEPT" if is_kept else "REMOVED"

            # Draw status box
            cv2.rectangle(frame, (10, 10), (180, 60), overlay_color, -1)
            cv2.rectangle(frame, (10, 10), (180, 60), (255, 255, 255), 2)

            # Add text
            cv2.putText(frame, status_text, (20, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()
