#!/usr/bin/env python3
"""
Automatically trims rest periods from workout videos using pose detection.
"""

import argparse
import os
import sys
from pose_extractor import PoseExtractor
from signal_processor import SignalProcessor
from segment_detector import SegmentDetector
from video_exporter import VideoExporter
from visualizer import Visualizer


def format_time(seconds: float) -> str:
    """Format seconds as MM:SS."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Automatic Rep Trimmer - Trim rest periods from workout videos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rep_trimmer.py input.mp4 output.mp4
  python rep_trimmer.py input.mp4 output.mp4 --visualize
        """
    )

    parser.add_argument('input_video', help='Path to input video file')
    parser.add_argument('output_video', help='Path to output trimmed video file')
    parser.add_argument('--visualize', action='store_true',
                       help='Create debug visualization video with pose overlay')
    parser.add_argument('--no-stream-copy', action='store_true',
                       help='Re-encode video instead of using stream copy (slower but more compatible)')

    args = parser.parse_args()

    if not os.path.exists(args.input_video):
        print(f"Error: Input video not found: {args.input_video}")
        sys.exit(1)

    try:
        extractor = PoseExtractor()
        wrist_coords, hip_coords, ankle_coords, timestamps, fps = extractor.extract_from_video(args.input_video)

        total_frames = len(timestamps)
        original_duration = timestamps[-1] if len(timestamps) > 0 else 0

        processor = SignalProcessor()
        wrist_velocity, hip_velocity, ankle_velocity = processor.process_coordinates(wrist_coords, hip_coords, ankle_coords)

        detector = SegmentDetector()
        segments = detector.detect_segments(wrist_velocity, hip_velocity, ankle_velocity, timestamps, fps)

        if not segments:
            print("No active segments detected. Check config.py thresholds.")
            sys.exit(1)

        total_kept_time = sum(end - start for start, end in segments)
        total_removed_time = original_duration - total_kept_time
        compression_ratio = (1 - total_kept_time / original_duration) * 100 if original_duration > 0 else 0

        if args.visualize:
            visualizer = Visualizer()
            vis_output = args.output_video.replace('.mp4', '_debug.mp4')
            active_frames = detector.detect_active_frames(wrist_velocity, hip_velocity, ankle_velocity)
            visualizer.create_visualization(args.input_video, vis_output, active_frames,
                                          wrist_velocity, hip_velocity, ankle_velocity)

        exporter = VideoExporter()
        use_stream_copy = not args.no_stream_copy
        exporter.export_segments(args.input_video, args.output_video, segments,
                                use_stream_copy=use_stream_copy)

        print(f"\nOriginal: {format_time(original_duration)} | Trimmed: {format_time(total_kept_time)} | Removed: {format_time(total_removed_time)} ({compression_ratio:.1f}%) | Segments: {len(segments)}")
        print(f"Saved: {args.output_video}")
        if args.visualize:
            print(f"Debug: {vis_output}")

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
