# repcv

Trims rest periods from workout videos using pose detection and signal processing.

## Overview

This tool uses computer vision (MediaPipe) for pose detection to identify when you're actively performing reps versus resting, then creates a trimmed video with only the active segments.

## Requirements

- Python 3.11 (MediaPipe does not support Python 3.13 yet)
- FFmpeg

## Installation

### Arch Linux

1. Install Python 3.11:
```bash
yay -S python311
```

2. Create virtual environment with Python 3.11:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Ensure FFmpeg is installed:
```bash
sudo pacman -S ffmpeg
# Check installation
ffmpeg -version
```

### Other Systems

1. Ensure Python 3.11 is installed (not 3.13):
```bash
python --version  # Should show 3.11.x
```

2. Create and activate virtual environment:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Install FFmpeg for your system

## Usage

Basic usage:
```bash
python rep_trimmer.py input.mp4 output.mp4
```

With debug visualization:
```bash
python rep_trimmer.py input.mp4 output.mp4 --visualize
```

Force re-encoding (slower but more compatible):
```bash
python rep_trimmer.py input.mp4 output.mp4 --no-stream-copy
```

## How It Works

1. **Pose Extraction**: Uses MediaPipe to extract wrist and ankle positions from each frame
2. **Signal Processing**: Calculates velocities and applies Savitzky-Golay filtering to reduce noise
3. **Anchor Rule Detection**: Identifies active frames where:
   - Wrists are moving (bar/weight movement)
   - Feet are stationary (planted, not walking)
4. **Segment Grouping**: Merges segments less than 3 seconds apart
5. **Padding**: Adds 2-3 seconds before/after each active segment
6. **Export**: Uses FFmpeg to extract and concatenate segments (lossless by default)

## Configuration

Edit `config.py` to adjust detection parameters:

- `ACTIVE_THRESHOLD`: Minimum wrist velocity to consider active
- `STATIONARY_THRESHOLD`: Maximum ankle velocity to consider stationary
- `SMOOTHING_WINDOW`: Smoothing filter window size
- `DILATION_GAP_SECONDS`: Max gap between segments to merge
- `PADDING_BEFORE_SECONDS`: Padding before active segments
- `PADDING_AFTER_SECONDS`: Padding after active segments

## Troubleshooting

**No active segments detected:**
- The thresholds may need adjustment for your specific video
- Try lowering `ACTIVE_THRESHOLD` or raising `STATIONARY_THRESHOLD` in `config.py`
- Use `--visualize` to see what the detector is identifying

## Output

- Trimmed video with only active segments
- Summary showing:
  - Original vs trimmed duration
  - Time/percentage removed
  - Number of segments kept
- Optional debug visualization (with `--visualize`) showing:
  - Pose landmarks overlaid on video
  - Active/rest status for each frame
  - Velocity values

