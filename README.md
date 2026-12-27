# Analizor Audio și Spectru FFT

Aplicație desktop în Python pentru analizarea și vizualizarea semnalelor audio în domeniul timp (forma de undă) și frecvență (spectru FFT), cu filtre audio de bază și măsurători live.

**Echipa:** E67 (Grupa 424E, ETTI – UNSTPB)  
**Autoare:** David Ana-Maria-Gabriela, Mușat Evelina Daniela

## Funcționalități
- Două surse de semnal: generator intern de test (300 / 1200 / 3500 Hz) și microfon live
- Vizualizare simultană timp–frecvență (Matplotlib + CustomTkinter)
- Filtre ideale în domeniul frecvență: Low-Pass, High-Pass, Band-Pass
- Măsurători live: Peak, RMS, Nivel (dBFS), Frecvență dominantă (Hz)
- Buton de pauză (Freeze) pentru inspectarea cadrelor

## Structura proiectului
- `main.py` — pornirea aplicației
- `gui.py` — interfața grafică (CustomTkinter + Matplotlib)
- `audio_engine.py` — procesarea semnalului, FFT, filtre și măsurători
- `requirements.txt` — bibliotecile necesare

## Instalare și rulare
```bash
pip install -r requirements.txt
python main.py
