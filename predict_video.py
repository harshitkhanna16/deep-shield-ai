import argparse
from pathlib import Path

from video_model import DEFAULT_VIDEO_MODEL_PATH, load_video_model, predict_video_source


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether a video is ORIGINAL (REAL) or FAKE.")
    parser.add_argument("video_path", help="Path to an input video (.mp4, .avi, .mov, .webm)")
    parser.add_argument("--weights", default=str(DEFAULT_VIDEO_MODEL_PATH))
    args = parser.parse_args()

    video_file = Path(args.video_path)
    if not video_file.is_file():
        raise FileNotFoundError(f"Video not found: {video_file}")

    model, device = load_video_model(args.weights)
    result = predict_video_source(model, video_file, device, filename=video_file.name, include_frame_preview=False)

    print(f"Video: {video_file}")
    print(f"RESULT: {result['prediction']}")
    print(f"Original (REAL) Probability: {result['real_probability']}%")
    print(f"Fake Probability: {result['fake_probability']}%")
    print(f"Spatial & Landmark Stats: {result['video_stats']}")


if __name__ == "__main__":
    main()
