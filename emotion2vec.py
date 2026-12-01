import os
from funasr import AutoModel
import glob

# Ustawienia
DATA_FOLDER = "Data"
MODEL_NAME = "iic/emotion2vec_plus_large"

# 1. Wczytanie modelu (działa w tle)
print(f"Ładowanie modelu: {MODEL_NAME}...")
try:
    # Model zostanie pobrany i wczytany (dla pierwszego uruchomienia może potrwać dłuższą chwilę)
    model = AutoModel(model=MODEL_NAME, disable_update=True)
except Exception as e:
    print(f"Błąd ładowania modelu: {e}")
    exit()

# 2. Znalezienie wszystkich plików .wav
# Używamy glob, aby znaleźć ścieżki do wszystkich plików .wav w folderze Data
audio_files = glob.glob(os.path.join(DATA_FOLDER, "*.wav"))
print(f"Znaleziono {len(audio_files)} plików do analizy w folderze '{DATA_FOLDER}'.")

# 3. Przetwarzanie i analiza
# Wynik z funasr.generate jest listą słowników (jeden słownik na plik)
results = model.generate(audio_files, output_dir="./outputs", granularity="utterance", extract_embedding=False)

# 4. Wyświetlanie czytelnych wyników
print("\n" + "="*50)
model_short = MODEL_NAME.split("/")[-1]
print(f"             ANALIZA EMOCJI ({model_short})")
print("="*50)

# Etykiety z modelu są w formacie "chiński/angielski", użyjemy angielskiej części do czytelności
def format_label(label_str):
    """Zwraca angielską część etykiety (np. '难过/sad' -> 'sad')."""
    return label_str.split('/')[-1]

# Przetwarzanie wyników
for res in results:
    key = res['key']  # Nazwa pliku
    labels = res['labels']
    scores = res['scores']
    
    # Łączenie etykiet i wyników oraz sortowanie malejąco wg prawdopodobieństwa
    emotion_data = list(zip(labels, scores))
    emotion_data.sort(key=lambda item: item[1], reverse=True)
    
    print(f"\n📁 Plik: {key}")
    print("-" * (len(key) + 8))
    
    # Wyświetlenie tylko 3 najwyższych emocji
    print(f"{'Emocja':<15} | {'Prawdopodobieństwo':<20}")
    print(f"{'-'*15} + {'-'*20}")
    
    for label_str, score in emotion_data[:3]:
        emotion_name = format_label(label_str)
        print(f"{emotion_name:<15} | {score:>.4f} ({score*100:>.2f}%)")

print("\n" + "="*50)
print("Analiza zakończona.")