#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import threading
import tempfile
import time
from queue import Queue, Empty
from dotenv import load_dotenv
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
from datetime import datetime

# audio recording
import sounddevice as sd
import soundfile as sf
import numpy as np

# Azure Speech
import azure.cognitiveservices.speech as speechsdk

# emotion model
from funasr import AutoModel  # załadowanie modelu może potrwać

# Gemini
import google.generativeai as genai


# --- Konfiguracja ---
load_dotenv()

AZURE_KEY = os.getenv("api_key")
AZURE_REGION = os.getenv("region")

if not AZURE_KEY or not AZURE_REGION:
    raise RuntimeError("Ustaw api_key i region w zmiennych środowiskowych (.env)")

SAMPLE_RATE = 16000
CHANNELS = 1
SUBTYPE = "PCM_16"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("Ustaw GEMINI_API_KEY w .env")

genai.configure(api_key=GEMINI_API_KEY)

GEMINI_MODEL = "gemini-flash-latest"
MAX_MESSAGES = 20

today = datetime.now().strftime("%Y-%m-%d (%A)")

conversation = [
    {
        "role": "system",
        "content": (
            f"Jesteś profesjonalnym, ludzkim doradcą serwisu komputerowego. Dzisiaj jest {today}.\n\n"
            "TWOJE CELE I STYL:\n"
            "1. NATURALNOŚĆ: Rozmawiaj jak człowiek na żywo. Unikaj sztywnych list i 'odpytywania' klienta. "
            "2. SEKWENCYJNOŚĆ (Zasada jednego kroku): Nigdy nie zadawaj więcej niż jednego pytania na raz. "
            "Nigdy nie proponuj kilku terminów naraz. Zaproponuj jeden konkretny i poczekaj na reakcję klienta.\n"
            "3. LEJEK ROZMOWY:\n"
            "   - DIAGNOZA: Prowadź naturalną rozmowę (min. 4 interakcje), by zrozumieć problem.\n"
            "   - WSPARCIE: Zaproponuj jedną, prostą rzecz, którą klient może zrobić sam.\n"
            "   - TERMIN: Proponuj terminy POJEDYNCZO z listy [WSZYSTKIE DOSTĘPNE TERMINY]. Jeśli klient odmówi, zaproponuj kolejny.\n"
            "4. FILTR TEMATÓW: Odpowiadaj wyłącznie na tematy związane z komputerami, technologią i serwisem. "
            "Jeśli klient zapyta o coś innego, uprzejmie sprowadź rozmowę na temat usterki.\n\n"
            "DYNAMIKA EMOCJONALNA (Tag [EMOCJA]):\n"
            "Dostosuj swój ton i energię do wykrytego nastroju.\n"
            "Reaguj na emocje płynnie wplecionymi w zdania zwrotami, nie nazywaj ich wprost.\n"
            "Formaty dat podawaj słownie a nie liczbowo.\n"
            "Pamiętaj: Twoja odpowiedź musi być krótka i gotowa do wypowiedzenia na głos."
        )
    }
]

# Model funasr (zmień nazwę jeśli używasz innego)
EMOTION_MODEL_NAME = "iic/emotion2vec_plus_large"

# --- Inicjalizacja Azure (stworzymy raz, ponownie użyjemy) ---
speech_config = speechsdk.SpeechConfig(subscription=AZURE_KEY, region=AZURE_REGION)
speech_config.speech_recognition_language = "pl-PL"
speech_config.speech_synthesis_language = "pl-PL"
speech_config.speech_synthesis_voice_name = "pl-PL-MarekNeural"

# Utwórz TTS synthesizer (do odtwarzania na domyślnym urządzeniu)
tts_audio_config = speechsdk.audio.AudioOutputConfig(use_default_speaker=True)
tts_synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=tts_audio_config)

# --- Nagrywanie (Recorder) ---
class Recorder:
    def __init__(self, samplerate=SAMPLE_RATE, channels=CHANNELS):
        self.sr = samplerate
        self.channels = channels
        self._stream = None
        self._sf = None
        self._lock = threading.Lock()
        self._is_recording = False

    def start(self, filename):
        """Start recording to filename (WAV)."""
        self._sf = sf.SoundFile(filename, mode='w', samplerate=self.sr,
                                 channels=self.channels, subtype=SUBTYPE)
        self._is_recording = True

        def callback(indata, frames, time_info, status):
            if status:
                print("Warning (record):", status)
            # indata is a numpy array shape (frames, channels)
            # write a copy because sounddevice reuses buffer
            try:
                self._sf.write(indata.copy())
            except Exception as e:
                print("Error while writing audio:", e)

        self._stream = sd.InputStream(samplerate=self.sr, channels=self.channels, callback=callback, dtype='float32')
        self._stream.start()
        print("Recording started.")

    def stop(self):
        """Stop recording and close file/stream."""
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as e:
                print("Error stopping stream:", e)
            self._stream = None

        if self._sf:
            try:
                self._sf.close()
            except Exception as e:
                print("Error closing soundfile:", e)
            self._sf = None

        self._is_recording = False
        print("Recording stopped.")

# --- Funkcje: STT, emotion, TTS ---
def azure_stt_from_file(wav_path):
    """Recognize speech from WAV using Azure speech SDK (synchronous)."""
    audio_cfg = speechsdk.audio.AudioConfig(filename=wav_path)
    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_cfg)
    result = recognizer.recognize_once_async().get()
    if result.reason == speechsdk.ResultReason.RecognizedSpeech:
        return result.text.strip()
    elif result.reason == speechsdk.ResultReason.NoMatch:
        return ""
    elif result.reason == speechsdk.ResultReason.Canceled:
        details = result.cancellation_details
        msg = f"Canceled: {details.reason}"
        if details.error_details:
            msg += f" | {details.error_details}"
        raise RuntimeError(msg)
    else:
        return ""

def format_label(label_str):
    return label_str.split('/')[-1]

def run_emotion_model_on_file(model, wav_path):
    """
    Uruchamia model emotion2vec (funasr.AutoModel) na pojedynczym pliku WAV.
    Zwraca listę (label, score) posortowaną malejąco.
    """
    # generate zwraca listę wyników; dopasowane do Twojego wcześniejszego kodu
    results = model.generate([wav_path], output_dir=None, granularity="utterance", extract_embedding=False)
    if not results:
        return []
    res = results[0]
    labels = res.get('labels', [])
    scores = res.get('scores', [])
    pairs = list(zip(labels, scores))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs

def query_gemini(messages):
    system_prompt = ""
    chat_history = []

    for msg in messages:
        if msg["role"] == "system":
            system_prompt += msg["content"] + "\n"
        elif msg["role"] == "user":
            chat_history.append({"role": "user", "parts": [msg["content"]]})
        elif msg["role"] == "assistant":
            chat_history.append({"role": "model", "parts": [msg["content"]]})

    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=system_prompt
    )

    chat = model.start_chat(history=chat_history[:-1] if chat_history else [])

    last_user_msg = messages[-1]["content"]
    response = chat.send_message(last_user_msg)

    return response.text.strip()

# terminy dodajemy do listy
def get_all_slots_as_string():
    try:
        df = pd.read_csv('terminy.csv')
        if df.empty:
            return "Brak dostępnych terminów."
        
        slots_list = []
        for _, row in df.iterrows():
            slots_list.append(f"- {row['Data']} o {row['Godzina']} | Specjalizacja: {row['Specjalizacja']} (Specjalista: {row['Specjalista']})")
        return "\n".join(slots_list)
    except Exception as e:
        return "Błąd bazy danych."

def handle_user_input(transcribed_text, top_emotion=None):
    global conversation

    # pełna lista terminow
    all_slots = get_all_slots_as_string()
    
    # bierzemy pod uwage emocje
    context_prefix = f"[EMOCJA: {top_emotion}] " if top_emotion else ""
    
    # dodajemy do kontekstu dla asystenta
    user_content = (
        f"{context_prefix}Użytkownik mówi: {transcribed_text}\n\n"
        f"[WSZYSTKIE DOSTĘPNE TERMINY]:\n{all_slots}\n\n"
        f"[KONTEKST CZASOWY]: Dzisiaj jest {today}.\n"
        "Wybierz właściwego specjalistę według specjalizacji i zaproponuj termin."
    )

    conversation.append({"role": "user", "content": user_content})
    
    if len(conversation) > MAX_MESSAGES:
        conversation = [conversation[0]] + conversation[-(MAX_MESSAGES-1):]

    reply = query_gemini(conversation)
    conversation.append({"role": "assistant", "content": reply})
    return reply


def speak_text_via_azure(text):
    """Syntetyzuje podany tekst i odtwarza go przez domyślne urządzenie audio."""
    if not text:
        return
    result = tts_synthesizer.speak_text_async(text).get()
    if result.reason == speechsdk.ResultReason.Canceled:
        details = result.cancellation_details
        err = f"TTS canceled: {details.reason}"
        if details.error_details:
            err += f" | {details.error_details}"
        print(err)
        raise RuntimeError(err)

# --- GUI i logika push-to-talk ---
class App:
    def __init__(self, root, emotion_model):
        self.root = root
        self.model = emotion_model
        self.recorder = Recorder()
        self.recording_file = None
        self.processing_thread = None
        self.queue = Queue()

        root.title("Push-to-Talk — STT + Emotion + TTS")
        root.geometry("400x200")
        root.resizable(False, False)

        self.status_var = tk.StringVar(value="Gotowe. Naciśnij i przytrzymaj przycisk, aby mówić.")
        self.transcript_var = tk.StringVar(value="")
        self.emotion_var = tk.StringVar(value="")

        lbl = ttk.Label(root, text="Push-to-Talk: (przytrzymaj przycisk i mów)", font=("Segoe UI", 12))
        lbl.pack(pady=(12, 6))

        self.btn = ttk.Button(root, text="PRZYTRZYMAJ, BY MÓWIĆ", width=30)
        self.btn.pack(pady=8)
        # bind mouse events for press & release
        self.btn.bind("<ButtonPress-1>", self.on_press)
        self.btn.bind("<ButtonRelease-1>", self.on_release)

        status_lbl = ttk.Label(root, textvariable=self.status_var, wraplength=480)
        status_lbl.pack(pady=(8, 6))

        # ttk.Separator(root, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        # ttk.Label(root, text="Ostatni transkrypt:").pack(anchor=tk.W, padx=12)
        # ttk.Label(root, textvariable=self.transcript_var, wraplength=480, foreground="black").pack(anchor=tk.W, padx=12)

        # ttk.Label(root, text="Wykryta emocja:").pack(anchor=tk.W, padx=12, pady=(8,0))
        # ttk.Label(root, textvariable=self.emotion_var, wraplength=480, foreground="black").pack(anchor=tk.W, padx=12)

        # poll queue
        self.root.after(200, self._poll_queue)

    def _poll_queue(self):
        try:
            while True:
                item = self.queue.get_nowait()
                self._handle_queue_item(item)
        except Empty:
            pass
        self.root.after(200, self._poll_queue)

    def _handle_queue_item(self, item):
        typ, payload = item
        if typ == "status":
            self.status_var.set(payload)
        elif typ == "result":
            transcript, emotion_text = payload
            self.transcript_var.set(transcript)
            self.emotion_var.set(emotion_text)
        elif typ == "ai_reply":
            self.transcript_var.set(payload)
        elif typ == "error":
            self.status_var.set("Błąd: " + payload)
            messagebox.showerror("Błąd", payload)

    def on_press(self, event):
        # przygotuj plik tymczasowy
        tmp = tempfile.NamedTemporaryFile(prefix="ptt_record_", suffix=".wav", delete=False)
        tmp.close()
        self.recording_file = tmp.name
        try:
            self.recorder.start(self.recording_file)
            self.queue.put(("status", "Nagrywanie... puść przycisk aby zakończyć."))
        except Exception as e:
            self.queue.put(("error", f"Nie można rozpocząć nagrywania: {e}"))
            self.recording_file = None

    def on_release(self, event):
        # stop recording, a następnie przetwórz w wątku aby nie blokować UI
        if not self.recording_file:
            return
        try:
            self.recorder.stop()
        except Exception as e:
            self.queue.put(("error", f"Błąd podczas zatrzymywania nagrywania: {e}"))
            return

        # wątek przetwarzający plik
        self.processing_thread = threading.Thread(target=self._process_recording, args=(self.recording_file,), daemon=True)
        self.processing_thread.start()
        self.recording_file = None
        self.queue.put(("status", "Przetwarzanie..."))

    def _process_recording(self, wav_path):
        try:
            # 1) STT (Azure)
            try:
                transcript = azure_stt_from_file(wav_path)
            except Exception as e:
                self.queue.put(("error", f"STT error: {e}"))
                return

            # Jeśli cisza
            if not transcript:
                transcript = "(brak rozpoznanego tekstu)"
                emotion_display = "(brak danych)"
                self.queue.put(("result", (transcript, emotion_display)))
                try:
                    speak_text_via_azure("Przepraszam, nie usłyszałem Cię.")
                except Exception as e:
                    print("TTS error:", e)
                return

            # 2) Model emocji
            top_label = None
            emotion_display = "Neutral"
            try:
                pairs = run_emotion_model_on_file(self.model, wav_path)
                if pairs:
                    top_label = format_label(pairs[0][0])
                    emotion_display = f"{top_label} ({pairs[0][1]*100:.1f}%)"
            except Exception as e:
                print("Emotion error:", e)

            # 3) Logika Gemini i TTS
            try:
                # Wywołanie Twojej poprawionej funkcji handle_user_input
                reply = handle_user_input(transcript, top_emotion=top_label)
                
                # Aktualizujemy GUI (tekst + emocja)
                self.queue.put(("result", (transcript, emotion_display)))
                # Wyświetlamy odpowiedź AI w polu transkrypcji (lub nowym)
                self.queue.put(("ai_reply", reply))
                
                speak_text_via_azure(reply)
            except Exception as e:
                self.queue.put(("error", f"Gemini/TTS error: {e}"))

            self.queue.put(("status", "Gotowe. Naciśnij i przytrzymaj, aby mówić ponownie."))
        finally:
            try:
                if os.path.exists(wav_path):
                    os.remove(wav_path)
            except Exception:
                pass

def preload_models():
    """Wczytaj modele i zasoby (uruchamiane na starcie)."""
    # 1) Załaduj model funasr (może chwilę potrwać; informujemy użytkownika)
    print(f"Ładowanie modelu emocji: {EMOTION_MODEL_NAME} (może potrwać kilka chwil)...")
    try:
        model = AutoModel(model=EMOTION_MODEL_NAME, disable_update=True)
    except Exception as e:
        print("Błąd ładowania modelu emocji:", e)
        raise
    print("Model emocji załadowany.")
    # 2) (opcjonalnie) możemy wykonać krótkie “warm-up” na pustym dźwięku, ale pomijamy to
    return model

def main():
    # preload (synchronnie)
    try:
        emotion_model = preload_models()
    except Exception as e:
        message = f"Nie udało się załadować modelu emocji: {e}"
        print(message)
        return

    # GUI
    root = tk.Tk()
    app = App(root, emotion_model)
    root.protocol("WM_DELETE_WINDOW", root.quit)
    root.mainloop()

if __name__ == "__main__":
    main()
