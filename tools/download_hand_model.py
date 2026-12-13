import argparse
import hashlib
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="models/hand_landmarker.task")
    a = p.parse_args()
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"{path}: {path.stat().st_size} bytes; sha256={digest}")


if __name__ == "__main__":
    main()
