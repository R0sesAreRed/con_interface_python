import os
import threading
from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk

load_dotenv()

api_key = os.getenv("api_key")
region = os.getenv("region")

if not api_key or not region:
    raise RuntimeError("Ustaw AZURE_API_KEY i AZURE_SPEECH_REGION w zmiennych środowiskowych")

speech_config = speechsdk.SpeechConfig(subscription=api_key, region=region)
speech_config.speech_recognition_language = "pl-PL"

def transcribe_file(path_wav, out_txt=None, print_interim=False):
    if out_txt is None:
        out_txt = f"transcript_{os.path.basename(path_wav)}.txt"

    audio_config = speechsdk.audio.AudioConfig(filename=path_wav)
    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)

    done = threading.Event()
    segments = []

    def on_recognizing(evt):
        if print_interim:
            print("[INTERIM]", evt.result.text)

    def on_recognized(evt):
        r = evt.result
        if r.reason == speechsdk.ResultReason.RecognizedSpeech:
            text = r.text.strip()
            # offset/duration są w 100-ns units
            try:
                offset_s = r.offset / 10_000_000
                dur_s = r.duration / 10_000_000
            except Exception:
                offset_s = None
                dur_s = None
            segments.append({"text": text, "offset": offset_s, "duration": dur_s})
            print(f"[RECOGNIZED] offset={offset_s:.2f}s dur={dur_s:.2f}s -> {text}")
        elif r.reason == speechsdk.ResultReason.NoMatch:
            print("[NO MATCH] brak rozpoznanej mowy w tym fragmencie")

    def on_canceled(evt):
        # evt.result.cancellation_details może być None w niektórych wersjach
        try:
            detail = evt.result.cancellation_details
            reason = detail.reason if detail else None
            error_details = detail.error_details if detail else None
        except Exception:
            reason = None
            error_details = None

        print("Canceled:", evt)
        if reason == speechsdk.CancellationReason.EndOfStream:
            # Koniec strumienia audio — traktujemy jako naturalne zakończenie
            print("CancellationReason.EndOfStream -> koniec audio")
            done.set()
        else:
            # Inne przyczyny - loguj i zakończ
            print("Cancellation reason:", reason, "details:", error_details)
            done.set()

    def on_session_stopped(evt):
        print("Session stopped:", evt)
        done.set()

    recognizer.recognizing.connect(on_recognizing)
    recognizer.recognized.connect(on_recognized)
    recognizer.canceled.connect(on_canceled)
    recognizer.session_stopped.connect(on_session_stopped)

    print("Start continuous recognition for file:", path_wav)
    recognizer.start_continuous_recognition()

    # czekamy aż done.set() zostanie wywołane (EndOfStream / session stopped / error)
    done.wait(timeout=3600)  # w razie potrzeby wydłuż timeout
    print("Stopping recognizer...")
    recognizer.stop_continuous_recognition()

    # zapisz transkrypcję
    with open(out_txt, "w", encoding="utf-8") as f:
        for seg in segments:
            if seg["offset"] is not None:
                f.write(f"[{seg['offset']:.2f}s - {seg['duration']:.2f}s] {seg['text']}\n")
            else:
                f.write(seg["text"] + "\n")

    print("Zapisano do:", out_txt)
    return segments

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 azure_run.py path/to/file.wav [out.txt]")
        sys.exit(1)
    transcribe_file(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)