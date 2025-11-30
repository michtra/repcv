"""
Signal processing module for pose data.
Calculates velocities and applies filtering to reduce noise.
"""

import numpy as np
from scipy.signal import savgol_filter
from typing import Tuple
import config


class SignalProcessor:
    """Process pose coordinate data to extract velocity signals."""

    def calculate_velocity(self, coords: np.ndarray) -> np.ndarray:
        """
        Calculate velocity from coordinate data.

        Args:
            coords: (N,) array of Y coordinates

        Returns:
            (N,) array of velocities (absolute values)
        """
        velocity = np.diff(coords, prepend=coords[0])
        velocity = np.abs(velocity)
        return velocity

    def smooth_signal(self, signal: np.ndarray) -> np.ndarray:
        """
        Smooth signal using Savitzky-Golay filter.

        Args:
            signal: (N,) array of raw signal data

        Returns:
            (N,) array of smoothed signal
        """
        window_length = config.SMOOTHING_WINDOW
        polyorder = config.SAVGOL_POLY_ORDER

        if window_length % 2 == 0:
            window_length += 1

        if len(signal) < window_length:
            return signal

        try:
            smoothed = savgol_filter(signal, window_length, polyorder)
        except Exception:
            smoothed = signal

        return smoothed

    def process_coordinates(self, wrist_coords: np.ndarray, hip_coords: np.ndarray,
                           ankle_coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Process coordinate data to extract smoothed velocities.

        Args:
            wrist_coords: (N,) array of wrist Y coordinates
            hip_coords: (N,) array of hip Y coordinates
            ankle_coords: (N,) array of ankle Y coordinates

        Returns:
            Tuple of (wrist_velocity, hip_velocity, ankle_velocity)
            All are (N,) arrays of smoothed velocity values
        """
        wrist_velocity = self.calculate_velocity(wrist_coords)
        hip_velocity = self.calculate_velocity(hip_coords)
        ankle_velocity = self.calculate_velocity(ankle_coords)

        wrist_velocity_smooth = self.smooth_signal(wrist_velocity)
        hip_velocity_smooth = self.smooth_signal(hip_velocity)
        ankle_velocity_smooth = self.smooth_signal(ankle_velocity)

        return wrist_velocity_smooth, hip_velocity_smooth, ankle_velocity_smooth
