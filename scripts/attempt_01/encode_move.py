"""Encode and verify the apartment animation or its bedroom-door preview."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

from project_paths import RENDER_DIR
from shots import FRAME_COUNT, FRAME_RATE, PREVIEW_FRAME_COUNT


FULL_SIZE = (1280, 720)
PREVIEW_SIZES = (FULL_SIZE, (960, 540))
PNG_HEADER = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"


def _png_size(path):
    with path.open("rb") as file:
        header = file.read(24)
    if len(header) != 24 or not header.startswith(PNG_HEADER):
        raise ValueError(f"Invalid PNG header in {path}")
    return struct.unpack(">II", header[16:24])


def _allowed_size(size, preview):
    return size in PREVIEW_SIZES if preview else size == FULL_SIZE


def _check_frames(directory, frame_count, preview):
    expected = {f"frame_{number:05d}.png" for number in range(frame_count)}
    actual = {
        path.name for path in directory.iterdir()
        if path.is_file() and path.name.startswith("frame_") and path.suffix.lower() == ".png"
    }
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if missing or extra:
        raise ValueError(f"Expected {frame_count} contiguous PNGs in {directory}. "
                         f"Missing {len(missing)} {missing[:3]}, extra {len(extra)} {extra[:3]}.")

    size = _png_size(directory / "frame_00000.png")
    if not _allowed_size(size, preview):
        raise ValueError(f"Unsupported frame size {size}")
    for name in sorted(expected - {"frame_00000.png"}):
        actual_size = _png_size(directory / name)
        if actual_size != size:
            raise ValueError(f"Frame {name} has size {actual_size}, expected {size}")
    return size


def verify_video(path, frame_count, preview=False, expected_size=None):
    """Probe and decode the video, then check its geometry, timing and frame count."""
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries",
        "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames,nb_read_frames,duration",
        "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    if result.stderr.strip():
        raise ValueError(result.stderr.strip())
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected a video stream in {path}")

    stream = streams[0]
    size = stream.get("width"), stream.get("height")
    duration = float(stream.get("duration", "nan"))
    expected_duration = frame_count / FRAME_RATE
    expected_fields = {
        "codec_name": "h264", "pix_fmt": "yuv420p",
        "nb_frames": str(frame_count), "nb_read_frames": str(frame_count),
    }
    for field, value in expected_fields.items():
        if stream.get(field) != value:
            raise ValueError(f"Video field {field} is {stream.get(field)!r}, expected {value!r}")
    if not _allowed_size(size, preview) or (expected_size is not None and size != expected_size):
        raise ValueError(f"Unexpected video dimensions {size}")
    if Fraction(stream.get("avg_frame_rate", "0")) != FRAME_RATE:
        raise ValueError(f"Unexpected video frame rate {stream.get('avg_frame_rate')}")
    if not math.isclose(duration, expected_duration, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"Video duration is {duration:g}s, expected {expected_duration:g}s")
    return stream


def _encode(directory, output, frame_count, preview):
    size = _check_frames(directory, frame_count, preview)
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".encode_move_", dir=output.parent) as temp_dir:
        temporary_output = Path(temp_dir) / output.name
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-xerror", "-err_detect", "explode",
            "-framerate", str(FRAME_RATE), "-start_number", "0",
            "-i", str(directory / "frame_%05d.png"), "-frames:v", str(frame_count),
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(temporary_output),
        ], check=True)
        stream = verify_video(temporary_output, frame_count, preview, expected_size=size)
        temporary_output.replace(output)
    return stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, help="Directory of zero-based numbered PNGs")
    parser.add_argument("--output", type=Path, help="MP4 path")
    parser.add_argument("--preview", action="store_true", help="Encode or verify the 3-second door preview")
    parser.add_argument("--verify-only", action="store_true", help="Check an existing MP4 with ffprobe")
    args = parser.parse_args()

    frames = (args.frames or RENDER_DIR / ("preview_frames" if args.preview else "frames")).resolve()
    output = (args.output or RENDER_DIR / ("bedroom_preview.mp4" if args.preview else "furniture_move.mp4")).resolve()
    frame_count = PREVIEW_FRAME_COUNT if args.preview else FRAME_COUNT
    if output.suffix.lower() != ".mp4":
        parser.error("The output path must end in .mp4")

    try:
        if args.verify_only:
            stream = verify_video(output, frame_count, args.preview)
        else:
            stream = _encode(frames, output, frame_count, args.preview)
    except (OSError, ValueError, ZeroDivisionError, subprocess.CalledProcessError) as error:
        details = getattr(error, "stderr", None) or str(error)
        parser.exit(1, f"{details.strip()}\n")

    print(f"{output} | {stream['width']}x{stream['height']} | {FRAME_RATE} fps | "
          f"{frame_count} frames | {float(stream['duration']):g} s")


if __name__ == "__main__":
    main()
