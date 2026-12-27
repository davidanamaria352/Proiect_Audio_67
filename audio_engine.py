import threading
import numpy as np
import sounddevice as sd


FILTER_NONE = "Fără filtru"
FILTER_LOW_PASS = "Trece-jos (Low-Pass)"
FILTER_HIGH_PASS = "Trece-sus (High-Pass)"
FILTER_BAND_PASS = "Trece-bandă (Band-Pass)"

FILTER_NAMES = [FILTER_NONE, FILTER_LOW_PASS, FILTER_HIGH_PASS, FILTER_BAND_PASS]


class AudioEngine:
    def __init__(self, sample_rate=44100, block_size=2048):
        self.sample_rate = sample_rate
        self.block_size = block_size

        self.freqs = np.fft.rfftfreq(self.block_size, d=1.0 / self.sample_rate)
        self.window = np.hanning(self.block_size)
        self.window_sum = float(np.sum(self.window))

        self._lock = threading.Lock()
        self._latest_mic_block = np.zeros(self.block_size, dtype=np.float32)
        self._stream = None
        self._sample_index = 0

    def start_microphone(self):
        if self._stream is not None:
            return True, "Microfon activ"

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
            )
            self._stream.start()
            return True, "Microfon activ"
        except Exception as err:
            self._stream = None
            return False, f"Eroare microfon: {err}"

    def stop_microphone(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _audio_callback(self, indata, frames, time_info, status):
        mono = indata[:, 0].copy()
        with self._lock:
            if len(mono) == self.block_size:
                self._latest_mic_block = mono
            else:
                padded = np.zeros(self.block_size, dtype=np.float32)
                n = min(len(mono), self.block_size)
                padded[:n] = mono[:n]
                self._latest_mic_block = padded

    def get_raw_signal(self, source):
        if source == "Microfon":
            with self._lock:
                return self._latest_mic_block.copy()

        indices = np.arange(self._sample_index, self._sample_index + self.block_size)
        self._sample_index = (self._sample_index + self.block_size) % self.sample_rate
        t = indices / self.sample_rate

        signal = (
            0.5 * np.sin(2.0 * np.pi * 300.0 * t)
            + 0.3 * np.sin(2.0 * np.pi * 1200.0 * t)
            + 0.2 * np.sin(2.0 * np.pi * 3500.0 * t)
        )
        return signal.astype(np.float32)

    def apply_filter(self, signal, filter_name, cutoff_1, cutoff_2):
        if filter_name == FILTER_NONE:
            return signal

        spectrum = np.fft.rfft(signal)

        if filter_name == FILTER_LOW_PASS:
            mask = self.freqs <= cutoff_1
        elif filter_name == FILTER_HIGH_PASS:
            mask = self.freqs >= cutoff_1
        elif filter_name == FILTER_BAND_PASS:
            f_low = min(cutoff_1, cutoff_2)
            f_high = max(cutoff_1, cutoff_2)
            mask = (self.freqs >= f_low) & (self.freqs <= f_high)
        else:
            return signal

        return np.fft.irfft(spectrum * mask, n=self.block_size)

    def process(self, source, filter_name, cutoff_1, cutoff_2):
        raw = self.get_raw_signal(source)
        filtered = self.apply_filter(raw, filter_name, cutoff_1, cutoff_2)

        magnitude = (2.0 / self.window_sum) * np.abs(np.fft.rfft(filtered * self.window))
        magnitude[0] /= 2.0
        magnitude[-1] /= 2.0

        peak = float(np.max(np.abs(filtered)))
        rms = float(np.sqrt(np.mean(filtered ** 2)))
        dbfs = float(20.0 * np.log10(max(rms, 1e-6)))

        if rms >= 0.001:
            dom_idx = int(np.argmax(magnitude[1:])) + 1
            dom_freq = float(self.freqs[dom_idx])
        else:
            dom_freq = 0.0

        return {
            "signal": filtered,
            "freqs": self.freqs,
            "magnitude": magnitude,
            "peak": peak,
            "rms": rms,
            "dbfs": dbfs,
            "dom_freq": dom_freq,
        }