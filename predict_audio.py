import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, hf_hub_download

from audio_model import DEFAULT_AUDIO_MODEL_PATH, load_audio_model, predict_audio_bytes


def predict_single_file(audio_path: Path, weights_path: str) -> None:
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model, device = load_audio_model(weights_path)
    result = predict_audio_bytes(
        model,
        audio_path.read_bytes(),
        device,
        filename=audio_path.name,
        include_spectrogram=False,
    )
    print(f"Audio: {audio_path}")
    print(f"RESULT: {result['prediction']}")
    print(f"Original (REAL) Probability: {result['real_probability']}%")
    print(f"Fake Probability: {result['fake_probability']}%")
    print(f"Audio Stats: {result['audio_stats']}")


def predict_dfbench(weights_path: str, limit: int, output_csv: Path) -> None:
    """Download samples from DFBench/DFBench_Speech25 and export predictions CSV."""
    model, device = load_audio_model(weights_path)
    api = HfApi()
    repo_files = [
        f
        for f in api.list_repo_files("DFBench/DFBench_Speech25", repo_type="dataset")
        if f.startswith("dataset/")
    ]
    if limit:
        repo_files = repo_files[:limit]

    rows = []
    for idx, repo_file in enumerate(repo_files):
        local_path = Path(
            hf_hub_download(
                repo_id="DFBench/DFBench_Speech25",
                filename=repo_file,
                repo_type="dataset",
                cache_dir="audio_cache",
            )
        )
        filename = local_path.name
        try:
            result = predict_audio_bytes(
                model,
                local_path.read_bytes(),
                device,
                filename=filename,
                include_spectrogram=False,
            )
        except Exception as exc:
            print(f"[{idx + 1}] {filename} -> skipped ({exc})")
            continue
        label_str = "real" if result["is_real"] else "fake"
        rows.append((filename, label_str, result["real_probability"], result["fake_probability"]))
        print(f"[{idx + 1}] {filename} -> {label_str} (real={result['real_probability']}%)")

    with output_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        for filename, label_str, _, _ in rows:
            writer.writerow([filename, label_str])
    print(f"\nSaved {len(rows)} DFBench predictions to {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether speech audio is REAL or FAKE.")
    parser.add_argument("audio_path", nargs="?", help="Path to an audio file (.wav, .mp3, .flac, .ogg, .m4a)")
    parser.add_argument("--weights", default=str(DEFAULT_AUDIO_MODEL_PATH))
    parser.add_argument("--dfbench", action="store_true", help="Run inference on DFBench/DFBench_Speech25 samples")
    parser.add_argument("--limit", type=int, default=10, help="Number of DFBench samples to evaluate")
    parser.add_argument("--output-csv", default="dfbench_predictions.csv")
    args = parser.parse_args()

    if args.dfbench:
        predict_dfbench(args.weights, args.limit, Path(args.output_csv))
    elif args.audio_path:
        predict_single_file(Path(args.audio_path), args.weights)
    else:
        parser.error("Provide an audio_path or pass --dfbench.")


if __name__ == "__main__":
    main()
