"""
Video export module using FFmpeg.
Extracts and concatenates video segments.
"""

import os
import shutil
import ffmpeg
from typing import List, Tuple
import tempfile


class VideoExporter:
    """Export trimmed video using FFmpeg."""

    def __init__(self):
        self.temp_files = []

    def export_segments(self, input_video: str, output_video: str, segments: List[Tuple[float, float]],
                       use_stream_copy: bool = True):
        """
        Export video with only the specified segments.

        Args:
            input_video: Path to input video file
            output_video: Path to output video file
            segments: List of (start_time, end_time) tuples in seconds
            use_stream_copy: If True, use stream copy (lossless). If False, re-encode.

        Raises:
            ValueError: If no segments provided
        """
        if not segments:
            raise ValueError("No segments to export!")

        temp_dir = tempfile.mkdtemp()
        segment_files = []

        try:
            for i, (start_time, end_time) in enumerate(segments):
                duration = end_time - start_time
                temp_file = os.path.join(temp_dir, f"segment_{i:04d}.mp4")
                segment_files.append(temp_file)

                try:
                    if use_stream_copy:
                        # Use stream copy for lossless extraction (fast)
                        (
                            ffmpeg
                            .input(input_video, ss=start_time, t=duration)
                            .output(temp_file, codec='copy', avoid_negative_ts='make_zero')
                            .overwrite_output()
                            .run(capture_stdout=True, capture_stderr=True, quiet=True)
                        )
                    else:
                        # Re-encode (slower but more compatible)
                        (
                            ffmpeg
                            .input(input_video, ss=start_time, t=duration)
                            .output(temp_file, vcodec='libx264', acodec='aac')
                            .overwrite_output()
                            .run(capture_stdout=True, capture_stderr=True, quiet=True)
                        )
                except ffmpeg.Error as e:
                    print(f"Error extracting segment {i+1}: {e.stderr.decode()}")
                    raise

            if len(segment_files) == 1:
                shutil.move(segment_files[0], output_video)
            else:
                self._concatenate_videos(segment_files, output_video, use_stream_copy)

        finally:
            # Cleanup temporary files
            self._cleanup(temp_dir, segment_files)

    def _concatenate_videos(self, segment_files: List[str], output_file: str, use_stream_copy: bool):
        """
        Concatenate multiple video files using FFmpeg concat demuxer.

        Args:
            segment_files: List of video file paths to concatenate
            output_file: Output video path
            use_stream_copy: If True, use stream copy. If False, re-encode.
        """
        # Create concat file list
        concat_file = os.path.join(os.path.dirname(segment_files[0]), 'concat_list.txt')

        with open(concat_file, 'w') as f:
            for segment_file in segment_files:
                # FFmpeg concat requires proper escaping
                escaped_path = segment_file.replace("'", "'\\''")
                f.write(f"file '{escaped_path}'\n")

        try:
            if use_stream_copy:
                # Use concat demuxer with stream copy (fast, lossless)
                (
                    ffmpeg
                    .input(concat_file, format='concat', safe=0)
                    .output(output_file, codec='copy')
                    .overwrite_output()
                    .run(capture_stdout=True, capture_stderr=True, quiet=True)
                )
            else:
                # Re-encode
                (
                    ffmpeg
                    .input(concat_file, format='concat', safe=0)
                    .output(output_file, vcodec='libx264', acodec='aac')
                    .overwrite_output()
                    .run(capture_stdout=True, capture_stderr=True, quiet=True)
                )
        except ffmpeg.Error as e:
            print(f"Error concatenating videos: {e.stderr.decode()}")
            raise
        finally:
            # Remove concat list file
            if os.path.exists(concat_file):
                os.remove(concat_file)

    def _cleanup(self, temp_dir: str, segment_files: List[str]):
        """
        Clean up temporary files and directory.

        Args:
            temp_dir: Temporary directory path
            segment_files: List of segment file paths
        """
        for segment_file in segment_files:
            if os.path.exists(segment_file):
                try:
                    os.remove(segment_file)
                except Exception:
                    pass

        try:
            os.rmdir(temp_dir)
        except Exception:
            pass
