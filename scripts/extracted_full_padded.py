import argparse
import contextlib
import os
import json
from pathlib import Path
from urllib.request import urlretrieve
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from tqdm import tqdm


DATASET_DIR = Path("dataset/WLASL2000")
ANNOTATION_FILE = Path("dataset/WLASL_v0.3.json")
OUTPUT_DIR = Path("landmarks/WLASL2000_padded")
TARGET_FRAMES = 60
LANDMARK_DIMS = 258

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "holistic_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task"


def ensure_model_file():
    if MODEL_PATH.exists():
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe model to {MODEL_PATH}")
    urlretrieve(MODEL_URL, MODEL_PATH)


def landmark_list_to_array(landmarks, count, dims):
    if not landmarks:
        return np.zeros(count * dims, dtype=np.float32)

    values = []

    for lm in landmarks[:count]:
        values.extend([
            lm.x or 0.0,
            lm.y or 0.0,
            lm.z or 0.0,
        ])

        if dims == 4:
            values.append(lm.visibility or 0.0)

    while len(values) < count * dims:
        values.append(0.0)

    return np.array(values, dtype=np.float32)


def extract_video_landmarks(video_path):
    cap = cv2.VideoCapture(str(video_path))
    frames = []

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25

    options = vision.HolisticLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )

    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        frame_index = 0

        while cap.isOpened():
            success, frame = cap.read()

            if not success:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb = np.ascontiguousarray(frame_rgb)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            timestamp_ms = int(frame_index * 1000 / fps)
            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            pose = landmark_list_to_array(results.pose_landmarks, 33, 4)
            left_hand = landmark_list_to_array(results.left_hand_landmarks, 21, 3)
            right_hand = landmark_list_to_array(results.right_hand_landmarks, 21, 3)

            frame_landmarks = np.concatenate([pose, left_hand, right_hand])
            frames.append(frame_landmarks)
            frame_index += 1

    cap.release()

    if not frames:
        return np.empty((0, 258), dtype=np.float32)

    return np.stack(frames).astype(np.float32)


def normalize_sequence(sequence, target_frames=TARGET_FRAMES):
    if len(sequence) == 0:
        return np.zeros((target_frames, LANDMARK_DIMS), dtype=np.float32)

    if len(sequence) >= target_frames:
        indices = np.linspace(0, len(sequence) - 1, target_frames).astype(int)
        return sequence[indices].astype(np.float32)

    padding = np.zeros((target_frames - len(sequence), LANDMARK_DIMS), dtype=np.float32)
    return np.concatenate([sequence, padding], axis=0).astype(np.float32)


def load_wlasl_metadata():
    with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    metadata = {}

    for item in data:
        gloss = item["gloss"]

        for instance in item["instances"]:
            video_id = instance["video_id"]
            split = instance["split"]

            metadata[video_id] = {
                "gloss": gloss,
                "split": split,
            }

    return metadata


def is_valid_landmark_file(output_path):
    if not output_path.exists():
        return False

    try:
        landmarks = np.load(output_path)
    except Exception:
        return False

    return landmarks.shape == (TARGET_FRAMES, LANDMARK_DIMS)


def save_landmarks_atomic(output_path, landmarks):
    temp_path = output_path.with_suffix(".tmp.npy")
    np.save(temp_path, landmarks)
    temp_path.replace(output_path)


@contextlib.contextmanager
def suppress_stderr():
    stderr_fd = 2
    saved_stderr_fd = os.dup(stderr_fd)

    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), stderr_fd)
            yield
    finally:
        os.dup2(saved_stderr_fd, stderr_fd)
        os.close(saved_stderr_fd)


def process_video(task):
    video_path, output_path = task
    video_path = Path(video_path)
    output_path = Path(output_path)

    if is_valid_landmark_file(output_path):
        return {
            "status": "skipped",
            "video_id": video_path.stem,
            "output_path": str(output_path),
        }

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with suppress_stderr():
            raw_landmarks = extract_video_landmarks(video_path)
        landmarks = normalize_sequence(raw_landmarks)
        save_landmarks_atomic(output_path, landmarks)
    except Exception as error:
        return {
            "status": "error",
            "video_id": video_path.stem,
            "output_path": str(output_path),
            "error": str(error),
        }

    return {
        "status": "saved",
        "video_id": video_path.stem,
        "output_path": str(output_path),
        "raw_shape": raw_landmarks.shape,
        "saved_shape": landmarks.shape,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Extract WLASL landmarks with MediaPipe Tasks.")
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Number of CPU worker processes to use.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process this many videos. Useful for quick tests.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_model_file()

    metadata = load_wlasl_metadata()
    video_paths = sorted(DATASET_DIR.glob("*.mp4"))
    all_tasks = []
    pending_tasks = []
    missing_metadata = 0
    skipped = 0

    for video_path in video_paths:
        video_id = video_path.stem

        if video_id not in metadata:
            missing_metadata += 1
            continue

        gloss = metadata[video_id]["gloss"]
        split = metadata[video_id]["split"]
        output_path = OUTPUT_DIR / split / gloss / f"{video_id}.npy"
        task = (str(video_path), str(output_path))
        all_tasks.append(task)

    if args.limit is not None:
        all_tasks = all_tasks[:args.limit]

    for task in all_tasks:
        _, output_path = task

        if is_valid_landmark_file(Path(output_path)):
            skipped += 1
            continue

        pending_tasks.append(task)

    workers = max(1, min(args.workers, len(pending_tasks) or 1))
    saved = 0
    errors = []
    total_videos = len(all_tasks)

    if missing_metadata:
        print(f"Skipping {missing_metadata} videos with no metadata")

    print(f"WLASL2000 videos: {total_videos}")
    print(f"Already extracted: {skipped}")
    print(f"Need extraction: {len(pending_tasks)}")
    print(f"CPU workers: {workers}")
    print(f"Saving normalized landmarks with shape ({TARGET_FRAMES}, {LANDMARK_DIMS})")

    with tqdm(
        total=total_videos,
        initial=skipped,
        desc="WLASL2000 overall",
        unit="video",
        dynamic_ncols=True,
    ) as progress:
        if pending_tasks:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(process_video, task) for task in pending_tasks]

                for future in as_completed(futures):
                    result = future.result()

                    if result["status"] == "saved":
                        saved += 1
                    elif result["status"] == "skipped":
                        skipped += 1
                    else:
                        errors.append(result)
                        tqdm.write(f"Error {result['video_id']}: {result['error']}")

                    progress.set_postfix(saved=saved, skipped=skipped, errors=len(errors))
                    progress.update(1)

        else:
            progress.set_postfix(saved=saved, skipped=skipped, errors=len(errors))

    print(f"Finished WLASL2000. saved={saved}, skipped={skipped}, errors={len(errors)}")

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
