import speech_recognition as sr
from moviepy.editor import VideoFileClip
import os


def video_to_text(video_path, output_txt_path=None):
    """
    Convert video to text by extracting audio and using speech recognition

    Args:
        video_path: Path to the video file
        output_txt_path: Optional path to save the transcription (defaults to video name + .txt)
    """

    # Extract audio from video
    print("Extracting audio from video...")
    video = VideoFileClip(video_path)
    audio_path = "temp_audio.wav"
    video.audio.write_audiofile(audio_path, codec='pcm_s16le')
    video.close()

    # Initialize recognizer
    recognizer = sr.Recognizer()

    # Convert audio to text
    print("Converting speech to text...")
    with sr.AudioFile(audio_path) as source:
        audio_data = recognizer.record(source)

        try:
            # Using Google Speech Recognition (free)
            text = recognizer.recognize_google(audio_data)
            print("\nTranscription:")
            print(text)

            # Save to file if output path is provided
            if output_txt_path is None:
                output_txt_path = os.path.splitext(video_path)[0] + ".txt"

            with open(output_txt_path, 'w', encoding='utf-8') as f:
                f.write(text)

            print(f"\nTranscription saved to: {output_txt_path}")

        except sr.UnknownValueError:
            print("Speech recognition could not understand the audio")
        except sr.RequestError as e:
            print(f"Could not request results; {e}")

    # Clean up temporary audio file
    os.remove(audio_path)

    return text


# Example usage
if __name__ == "__main__":
    video_file = "video1.mp4"  # Replace with your video path
    video_to_text(video_file)