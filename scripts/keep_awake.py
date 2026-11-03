"""Keep Windows and the display awake until a file contains a marker. Dimming the screen is fine.

Power settings are not changed: the request ends with this process.
  python scripts/keep_awake.py <file> <marker> [max_hours]
"""
import ctypes
import sys
import time
from pathlib import Path

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002  # on Modern Standby laptops, the display turning off starts standby


def main():
    path, marker = Path(sys.argv[1]), sys.argv[2]
    deadline = time.time() + float(sys.argv[3] if len(sys.argv) > 3 else 6) * 3600
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    print("keeping the system awake", flush=True)
    while time.time() < deadline:
        if path.exists() and marker in path.read_text(errors="ignore"):
            print("marker found", flush=True)
            break
        time.sleep(30)
    else:
        print("time limit reached", flush=True)
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


if __name__ == "__main__":
    main()
