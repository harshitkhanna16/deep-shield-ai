import argparse
from pathlib import Path

from PIL import Image

from model import DEFAULT_MODEL_PATH, load_model, predict_pil_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether an image is REAL or FAKE.")
    parser.add_argument(
        "image_path",
        nargs="?",
        default="test_image.jpg",
        help="Path to the input image (default: test_image.jpg)",
    )
    parser.add_argument(
        "--weights",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to trained model weights (.pth)",
    )
    args = parser.parse_args()

    image_file = Path(args.image_path)
    if not image_file.is_file():
        raise FileNotFoundError(f"Image not found: {image_file}")

    model, device = load_model(args.weights)
    image = Image.open(image_file)
    result = predict_pil_image(model, image, device)

    print(f"Image: {image_file}")
    print(f"RESULT: {result['prediction']}")
    print(f"Original (REAL) Probability: {result['real_probability']}%")
    print(f"Fake Probability: {result['fake_probability']}%")


if __name__ == "__main__":
    main()
