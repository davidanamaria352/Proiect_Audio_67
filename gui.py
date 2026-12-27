import customtkinter as ctk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from audio_engine import AudioEngine, FILTER_BAND_PASS, FILTER_NAMES, FILTER_NONE


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class AudioAnalyzerApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Analizor Audio și Spectru FFT - Echipa 67")
        self.geometry("1150x700")
        self.minsize(950, 600)

        self.engine = AudioEngine(sample_rate=44100, block_size=2048)
        self.display_samples = 512
        self.time_axis_ms = (
            np.arange(self.display_samples) / self.engine.sample_rate * 1000.0
        )

        self.is_running = True
        self.current_source = "Generator test"
        self.after_id = None

        self._build_layout()
        self._build_plots()
        self._on_filter_change(FILTER_NONE)

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._update_loop()

    def _build_layout(self):
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        sidebar = ctk.CTkFrame(self, width=280, corner_radius=12)
        sidebar.grid(row=0, column=0, padx=(12, 6), pady=12, sticky="ns")
        sidebar.grid_propagate(False)

        title_lbl = ctk.CTkLabel(
            sidebar,
            text="Analizor Audio FFT",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        title_lbl.pack(padx=16, pady=(16, 4), anchor="w")

        subtitle_lbl = ctk.CTkLabel(
            sidebar,
            text="Echipa 67 • Semnal în timp & frecvență",
            font=ctk.CTkFont(size=12),
            text_color="#9ca3af",
        )
        subtitle_lbl.pack(padx=16, pady=(0, 14), anchor="w")

        ctk.CTkLabel(sidebar, text="Sursă semnal", font=ctk.CTkFont(weight="bold")).pack(
            padx=16, pady=(4, 4), anchor="w"
        )
        self.source_switch = ctk.CTkSegmentedButton(
            sidebar,
            values=["Generator test", "Microfon"],
            command=self._on_source_change,
        )
        self.source_switch.set("Generator test")
        self.source_switch.pack(padx=16, pady=(0, 12), fill="x")

        self.toggle_btn = ctk.CTkButton(
            sidebar,
            text="Pauză (Freeze)",
            command=self._toggle_running,
            height=36,
        )
        self.toggle_btn.pack(padx=16, pady=(0, 16), fill="x")

        ctk.CTkLabel(sidebar, text="Filtru audio", font=ctk.CTkFont(weight="bold")).pack(
            padx=16, pady=(2, 4), anchor="w"
        )
        self.filter_menu = ctk.CTkOptionMenu(
            sidebar,
            values=FILTER_NAMES,
            command=self._on_filter_change,
        )
        self.filter_menu.set(FILTER_NONE)
        self.filter_menu.pack(padx=16, pady=(0, 12), fill="x")

        self.cutoff1_label = ctk.CTkLabel(sidebar, text="Frecvență tăiere 1: 800 Hz")
        self.cutoff1_label.pack(padx=16, pady=(2, 0), anchor="w")
        self.cutoff1_slider = ctk.CTkSlider(
            sidebar,
            from_=100,
            to=7500,
            number_of_steps=148,
            command=self._on_cutoff1_change,
        )
        self.cutoff1_slider.set(800)
        self.cutoff1_slider.pack(padx=16, pady=(4, 10), fill="x")

        self.cutoff2_label = ctk.CTkLabel(sidebar, text="Frecvență tăiere 2: 2000 Hz")
        self.cutoff2_label.pack(padx=16, pady=(2, 0), anchor="w")
        self.cutoff2_slider = ctk.CTkSlider(
            sidebar,
            from_=200,
            to=7500,
            number_of_steps=146,
            command=self._on_cutoff2_change,
        )
        self.cutoff2_slider.set(2000)
        self.cutoff2_slider.pack(padx=16, pady=(4, 16), fill="x")

        metrics_card = ctk.CTkFrame(sidebar, corner_radius=10, fg_color="#1f2937")
        metrics_card.pack(padx=16, pady=(0, 12), fill="x")

        ctk.CTkLabel(
            metrics_card,
            text="Măsurători live",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(padx=12, pady=(10, 6), anchor="w")

        self.peak_label = ctk.CTkLabel(metrics_card, text="Peak: 0.000", anchor="w")
        self.peak_label.pack(padx=12, pady=2, fill="x")

        self.rms_label = ctk.CTkLabel(metrics_card, text="RMS: 0.000", anchor="w")
        self.rms_label.pack(padx=12, pady=2, fill="x")

        self.dbfs_label = ctk.CTkLabel(metrics_card, text="Nivel: -120.0 dBFS", anchor="w")
        self.dbfs_label.pack(padx=12, pady=2, fill="x")

        self.freq_label = ctk.CTkLabel(
            metrics_card,
            text="Frecvență dominantă: 0.0 Hz",
            anchor="w",
            font=ctk.CTkFont(weight="bold"),
            text_color="#38bdf8",
        )
        self.freq_label.pack(padx=12, pady=(2, 10), fill="x")

        self.status_label = ctk.CTkLabel(
            sidebar,
            text="Activ: Generator test (300/1200/3500 Hz)",
            font=ctk.CTkFont(size=11),
            text_color="#86efac",
            wraplength=245,
            justify="left",
        )
        self.status_label.pack(padx=16, pady=(4, 12), side="bottom", anchor="w")

        self.plot_frame = ctk.CTkFrame(self, corner_radius=12)
        self.plot_frame.grid(row=0, column=1, padx=(6, 12), pady=12, sticky="nsew")

    def _build_plots(self):
        self.fig = Figure(figsize=(8, 6), dpi=100, facecolor="#141824")
        self.ax_time = self.fig.add_subplot(2, 1, 1)
        self.ax_fft = self.fig.add_subplot(2, 1, 2)

        self.ax_time.set_facecolor("#1e2436")
        self.ax_time.set_title("Domeniul timp — Forma de undă", color="#f8fafc", fontsize=12)
        self.ax_time.set_xlabel("Timp (ms)", color="#cbd5e1")
        self.ax_time.set_ylabel("Amplitudine", color="#cbd5e1")
        self.ax_time.set_xlim(0, float(self.time_axis_ms[-1]))
        self.ax_time.set_ylim(-1.1, 1.1)
        self.ax_time.grid(True, color="#334155", linestyle=":", linewidth=0.8)
        self.ax_time.tick_params(colors="#cbd5e1")
        for spine in self.ax_time.spines.values():
            spine.set_color("#475569")

        zeros_time = np.zeros(self.display_samples)
        (self.time_line,) = self.ax_time.plot(
            self.time_axis_ms, zeros_time, color="#38bdf8", linewidth=1.4
        )

        self.ax_fft.set_facecolor("#1e2436")
        self.ax_fft.set_title("Domeniul frecvență — Spectru FFT", color="#f8fafc", fontsize=12)
        self.ax_fft.set_xlabel("Frecvență (Hz)", color="#cbd5e1")
        self.ax_fft.set_ylabel("Amplitudine", color="#cbd5e1")
        self.ax_fft.set_xlim(0, 8000)
        self.ax_fft.set_ylim(0, 0.65)
        self.ax_fft.grid(True, color="#334155", linestyle=":", linewidth=0.8)
        self.ax_fft.tick_params(colors="#cbd5e1")
        for spine in self.ax_fft.spines.values():
            spine.set_color("#475569")

        zeros_freq = np.zeros_like(self.engine.freqs)
        (self.fft_line,) = self.ax_fft.plot(
            self.engine.freqs, zeros_freq, color="#34d399", linewidth=1.4
        )

        self.cutoff_line_1 = self.ax_fft.axvline(
            800, color="#fbbf24", linestyle="--", linewidth=1.2, visible=False
        )
        self.cutoff_line_2 = self.ax_fft.axvline(
            2000, color="#fbbf24", linestyle="--", linewidth=1.2, visible=False
        )

        self.fig.tight_layout(pad=2.4)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

    def _on_source_change(self, choice):
        self.current_source = choice
        if choice == "Microfon":
            ok, msg = self.engine.start_microphone()
            if ok:
                self.status_label.configure(text="Activ: Microfon live", text_color="#86efac")
            else:
                self.status_label.configure(text=msg, text_color="#fca5a5")
        else:
            self.engine.stop_microphone()
            self.status_label.configure(
                text="Activ: Generator test (300/1200/3500 Hz)",
                text_color="#86efac",
            )

    def _on_filter_change(self, filter_name):
        if filter_name == FILTER_NONE:
            self.cutoff1_slider.configure(state="disabled")
            self.cutoff2_slider.configure(state="disabled")
            self.cutoff_line_1.set_visible(False)
            self.cutoff_line_2.set_visible(False)
        elif filter_name == FILTER_BAND_PASS:
            self.cutoff1_slider.configure(state="normal")
            self.cutoff2_slider.configure(state="normal")
            self.cutoff_line_1.set_visible(True)
            self.cutoff_line_2.set_visible(True)
        else:
            self.cutoff1_slider.configure(state="normal")
            self.cutoff2_slider.configure(state="disabled")
            self.cutoff_line_1.set_visible(True)
            self.cutoff_line_2.set_visible(False)

        self._update_cutoff_lines()

    def _on_cutoff1_change(self, value):
        self.cutoff1_label.configure(text=f"Frecvență tăiere 1: {int(round(value))} Hz")
        self._update_cutoff_lines()

    def _on_cutoff2_change(self, value):
        self.cutoff2_label.configure(text=f"Frecvență tăiere 2: {int(round(value))} Hz")
        self._update_cutoff_lines()

    def _update_cutoff_lines(self):
        f1 = float(self.cutoff1_slider.get())
        f2 = float(self.cutoff2_slider.get())
        self.cutoff_line_1.set_xdata([f1, f1])
        self.cutoff_line_2.set_xdata([f2, f2])

    def _toggle_running(self):
        self.is_running = not self.is_running
        if self.is_running:
            self.toggle_btn.configure(text="Pauză (Freeze)")
        else:
            self.toggle_btn.configure(text="Reia analiza")

    def _update_loop(self):
        if self.is_running:
            filter_name = self.filter_menu.get()
            f1 = float(self.cutoff1_slider.get())
            f2 = float(self.cutoff2_slider.get())

            data = self.engine.process(self.current_source, filter_name, f1, f2)

            self.time_line.set_ydata(data["signal"][: self.display_samples])

            magnitude = data["magnitude"]
            self.fft_line.set_ydata(magnitude)
            max_mag = float(np.max(magnitude))
            target_ylim = 0.65 if max_mag <= 0.58 else min(1.2, max_mag * 1.15)
            self.ax_fft.set_ylim(0, target_ylim)

            self.peak_label.configure(text=f"Peak: {data['peak']:.3f}")
            self.rms_label.configure(text=f"RMS: {data['rms']:.3f}")
            self.dbfs_label.configure(text=f"Nivel: {data['dbfs']:.1f} dBFS")
            self.freq_label.configure(text=f"Frecvență dominantă: {data['dom_freq']:.1f} Hz")

            self.canvas.draw_idle()

        self.after_id = self.after(50, self._update_loop)

    def _on_close(self):
        if self.after_id is not None:
            try:
                self.after_cancel(self.after_id)
            except Exception:
                pass
        self.engine.stop_microphone()
        self.destroy()