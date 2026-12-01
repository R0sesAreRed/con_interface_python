import os
import threading
import time
from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk

load_dotenv()

api_key = os.getenv("api_key")
region = os.getenv("region")

if not api_key or not region:
    raise RuntimeError("Ustaw AZURE_API_KEY i AZURE_SPEECH_REGION w zmiennych środowiskowych")

speech_config = speechsdk.SpeechConfig(subscription=api_key, region=region)
speech_config.speech_recognition_language = "pl-PL"

def run_realtime(out_file="mic_transcript.txt", print_interim=False):
    audio_config = speechsdk.audio.AudioConfig(use_default_microphone=True)
    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)

    done = threading.Event()
    transcripts = []

    def on_recognizing(evt):
        if print_interim:
            print("[INTERIM]", evt.result.text)

    def on_recognized(evt):
        r = evt.result
        if r.reason == speechsdk.ResultReason.RecognizedSpeech:
            txt = r.text.strip()
            transcripts.append(txt)
            print("[FINAL ]", txt)
        elif r.reason == speechsdk.ResultReason.NoMatch:
            print("[NO MATCH]")

    def on_canceled(evt):
        # Canceled może wystąpić przy błędach; logujemy i ustawiamy done
        print("CANCELED:", evt)
        try:
            details = evt.result.cancellation_details
            print("Cancellation reason:", details.reason, "| details:", details.error_details)
        except Exception:
            pass
        done.set()

    def on_session_stopped(evt):
        print("SESSION STOPPED:", evt)
        done.set()

    recognizer.recognizing.connect(on_recognizing)
    recognizer.recognized.connect(on_recognized)
    recognizer.canceled.connect(on_canceled)
    recognizer.session_stopped.connect(on_session_stopped)

    print("Start realtime recognition — mów do mikrofonu. Ctrl+C by zakończyć.")
    recognizer.start_continuous_recognition()

    try:
        # czekamy aż użytkownik przerwie (Ctrl+C) lub wystąpi done
        while not done.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("Przerwane przez użytkownika (KeyboardInterrupt). Kończę...")
    finally:
        recognizer.stop_continuous_recognition()
        # zapis
        with open(out_file, "w", encoding="utf-8") as f:
            for t in transcripts:
                f.write(t + "\n")
        print("Zapisano transkrypcję do:", out_file)

if __name__ == "__main__":
    run_realtime(print_interim=True)