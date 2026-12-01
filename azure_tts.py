import os
from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk

load_dotenv()

api_key = os.getenv("api_key")
region = os.getenv("region")

if not api_key or not region:
    raise RuntimeError("Ustaw AZURE_API_KEY i AZURE_SPEECH_REGION w zmiennych środowiskowych")

speech_config = speechsdk.SpeechConfig(subscription=api_key, region=region)
speech_config.speech_synthesis_language = "pl-PL"
speech_config.speech_synthesis_voice_name = "pl-PL-MarekNeural"  # polski głos

def text_to_speech(in_txt, out_wav=None):
    if out_wav is None:
        base = os.path.splitext(os.path.basename(in_txt))[0]
        out_wav = f"{base}_tts.wav"

    with open(in_txt, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if not text:
        raise ValueError("Plik tekstowy jest pusty!")

    audio_config = speechsdk.audio.AudioOutputConfig(filename=out_wav)
    synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=audio_config)

    print(f"Rozpoczynam syntezę tekstu z pliku: {in_txt}")
    result = synthesizer.speak_text_async(text).get()

    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        print(f"✅ Zapisano nagranie do pliku: {out_wav}")
    elif result.reason == speechsdk.ResultReason.Canceled:
        cancellation = result.cancellation_details
        print("❌ Synteza anulowana:", cancellation.reason)
        if cancellation.reason == speechsdk.CancellationReason.Error:
            print("Szczegóły błędu:", cancellation.error_details)
        raise RuntimeError("Synteza mowy nie powiodła się")

    return out_wav

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Użycie: python3 azure_tts.py path/to/file.txt [out.wav]")
        sys.exit(1)
    text_to_speech(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
