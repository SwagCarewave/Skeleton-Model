"""OpenCV writes MPEG-4 Part 2, which Windows' player cannot open. Re-encode finished videos to H.264."""
import os
import subprocess
from pathlib import Path


def to_h264(path):
    """Re-encode `path` in place to H.264 (yuv420p). Returns False if ffmpeg is unavailable or fails."""
    try:
        import imageio_ffmpeg
    except ImportError:
        print("imageio-ffmpeg is not installed; the video stays MPEG-4 Part 2", flush=True)
        return False
    path = Path(path)
    tmp = path.with_name(path.stem + ".h264.tmp.mp4")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    if subprocess.run(cmd).returncode != 0 or not tmp.exists():
        print(f"ffmpeg failed; {path} stays MPEG-4 Part 2", flush=True)
        return False
    os.replace(tmp, path)
    return True
