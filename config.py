# Velocity thresholds (normalized coordinates, 0.0-1.0)
WRIST_ACTIVE_THRESHOLD = 0.01  # 1% of screen height per frame
HIP_ACTIVE_THRESHOLD = 0.003  # 0.3% of screen height per frame (for squats)
STATIONARY_THRESHOLD = 0.030  # 3.0% of screen height per frame (tolerates body position changes during lifts)

# Signal processing
SMOOTHING_WINDOW = 15  # frames (0.5 seconds at 30fps)
SAVGOL_POLY_ORDER = 3  # polynomial order for Savitzky-Golay filter

# Segment grouping
DILATION_GAP_SECONDS = 3  # merge segments less than 3 seconds apart (handles brief pauses mid-rep)
MIN_SEGMENT_DURATION_SECONDS = 3  # minimum duration for a segment to be kept (filters out brief fidgeting)
PADDING_BEFORE_SECONDS = 0.5  # padding before active segment
PADDING_AFTER_SECONDS = 1  # padding after active segment

# MediaPipe landmark indices
WRIST_LEFT_IDX = 15
WRIST_RIGHT_IDX = 16
HIP_LEFT_IDX = 23
HIP_RIGHT_IDX = 24
ANKLE_LEFT_IDX = 27
ANKLE_RIGHT_IDX = 28

# Video settings
TARGET_FPS = 30  # assumed frame rate for calculations

# MediaPipe confidence threshold
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
