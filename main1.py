import whisper
import os
from pathlib import Path


def video_to_text_whisper(video_path, output_txt_path=None, model_size="base"):
    """
    Convert video to text using OpenAI's Whisper

    Args:
        video_path: Path to the video file
        output_txt_path: Optional path to save the transcription (defaults to video name + .txt)
        model_size: Whisper model size - "tiny", "base", "small", "medium", "large"
                   (larger = more accurate but slower)
    """

    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found!")
        return None

    print(f"Loading Whisper '{model_size}' model...")
    print("(First time will download the model - may take a few minutes)")
    model = whisper.load_model(model_size)

    print(f"\nTranscribing video: {video_path}")
    print("This may take a while depending on video length...")
    print("-" * 50)

    # Transcribe with progress
    result = model.transcribe(
        video_path,
        verbose=True,  # Shows progress
        language=None,  # Auto-detect language (or specify like 'en' for English)
    )

    # Extract transcription
    text = result["text"]

    # Display results
    print("\n" + "=" * 50)
    print("TRANSCRIPTION COMPLETE")
    print("=" * 50)
    print(text)
    print("=" * 50)

    # Save to file
    if output_txt_path is None:
        output_txt_path = os.path.splitext(video_path)[0] + ".txt"

    with open(output_txt_path, 'w', encoding='utf-8') as f:
        f.write(text)

    print(f"\n✓ Transcription saved to: {output_txt_path}")

    # Optional: Save detailed results with timestamps
    save_detailed = input("\nSave detailed transcription with timestamps? (y/n): ").lower()
    if save_detailed == 'y':
        detailed_path = os.path.splitext(video_path)[0] + "_detailed.txt"
        with open(detailed_path, 'w', encoding='utf-8') as f:
            for segment in result["segments"]:
                start = segment["start"]
                end = segment["end"]
                text_segment = segment["text"]
                f.write(f"[{start:.2f}s -> {end:.2f}s] {text_segment}\n")
        print(f"✓ Detailed transcription saved to: {detailed_path}")

    return text


def batch_transcribe(folder_path, model_size="base"):
    """
    Transcribe all videos in a folder

    Args:
        folder_path: Path to folder containing videos
        model_size: Whisper model size
    """
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm']

    folder = Path(folder_path)
    video_files = [f for f in folder.iterdir() if f.suffix.lower() in video_extensions]

    if not video_files:
        print(f"No video files found in {folder_path}")
        return

    print(f"Found {len(video_files)} video(s) to transcribe")

    for i, video_file in enumerate(video_files, 1):
        print(f"\n{'=' * 50}")
        print(f"Processing {i}/{len(video_files)}: {video_file.name}")
        print(f"{'=' * 50}")
        video_to_text_whisper(str(video_file), model_size=model_size)


# Example usage
if __name__ == "__main__":
    # Single video transcription
    video_file = "video4.mp4"  # Replace with your video path

    # Choose model size:
    # "tiny"   - Fastest, least accurate (~1GB)
    # "base"   - Good balance (~1GB) - RECOMMENDED
    # "small"  - Better accuracy (~2GB)
    # "medium" - High accuracy (~5GB)
    # "large"  - Best accuracy (~10GB)

    video_to_text_whisper(video_file, model_size="base")

    # Uncomment below to transcribe all videos in a folder:
    # batch_transcribe("path/to/your/video/folder", model_size="base")