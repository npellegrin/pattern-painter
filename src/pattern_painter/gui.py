"""Tkinter front-end: drop or open an image, tweak the settings, watch the
preview redraw, then save the four sheets.

This module is widgets, the event loop and threading only -- every bit of image
work goes through `PatternController`. Excluded from the coverage gate; the
logic worth testing lives in `gui_controller`.
"""

import queue
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from pattern_painter.gui_controller import PatternController, PatternParams, PreviewQuality
from pattern_painter.pipeline import Pattern

try:  # drag-and-drop is a nicety; the Open button always works without it
    from tkinterdnd2 import DND_FILES, TkinterDnD

    _RootBase = TkinterDnD.Tk
    _DND_FILES: str | None = DND_FILES
except ImportError:  # pragma: no cover
    _RootBase = tk.Tk
    _DND_FILES = None

_DEBOUNCE_MS = 400
_POLL_MS = 100
_PREVIEW_MAX_PX = 720


class _Job:
    """A rendering request paired with the token that tells stale results from fresh."""

    def __init__(self, token: int, kind: str, payload: object) -> None:
        self.token = token
        self.kind = kind  # "preview" or "save"
        self.payload = payload


class PatternPainterApp:
    def __init__(self) -> None:
        self._controller = PatternController()
        self._params = PatternParams()
        self._results: queue.Queue[_Job] = queue.Queue()
        self._token = 0
        self._debounce: str | None = None
        self._tk_images: dict[str, ImageTk.PhotoImage] = {}

        self._root = _RootBase()
        self._root.title("Pattern Painter")
        self._root.geometry("1100x820")
        self._build_layout()
        self._sync_widgets_from_params()
        self._root.after(_POLL_MS, self._drain_results)

    def run(self) -> None:
        self._root.mainloop()

    # -- layout ----------------------------------------------------------------

    def _build_layout(self) -> None:
        self._root.columnconfigure(0, weight=1)
        self._root.rowconfigure(0, weight=1)

        self._tabs = ttk.Notebook(self._root)
        self._tabs.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self._views = {
            "preview": self._add_image_tab("Aperçu"),
            "outline": self._add_image_tab("Patron"),
        }

        panel = ttk.Frame(self._root, padding=12)
        panel.grid(row=0, column=1, sticky="ns")
        self._build_controls(panel)

        if _DND_FILES is not None:
            self._root.drop_target_register(_DND_FILES)  # type: ignore[attr-defined]
            self._root.dnd_bind("<<Drop>>", self._on_drop)  # type: ignore[attr-defined]

    def _add_image_tab(self, title: str) -> ttk.Label:
        label = ttk.Label(self._tabs, anchor="center")
        self._tabs.add(label, text=title)
        return label

    def _build_controls(self, panel: ttk.Frame) -> None:
        ttk.Button(panel, text="Ouvrir une image…", command=self._open_dialog).pack(
            fill="x", pady=(0, 12)
        )

        self._colors = self._add_spinbox(panel, "Couleurs (avant fusion)", 2, 40, 1)
        self._dpi = self._add_spinbox(panel, "DPI d'export", 50, 300, 10)
        self._merge = self._add_scale(panel, "Fusion ΔE (CIELAB)", 0.0, 20.0, "{:.1f}")
        self._min_region = self._add_scale(panel, "Taille mini de région", 0.0, 0.05, "{:.4f}")

        ttk.Label(panel, text="Qualité d'aperçu").pack(anchor="w", pady=(12, 0))
        self._quality = tk.StringVar(value=PreviewQuality.FAST.label)
        ttk.Combobox(
            panel,
            textvariable=self._quality,
            values=[q.label for q in PreviewQuality],
            state="readonly",
        ).pack(fill="x")
        self._quality.trace_add("write", lambda *_: self._schedule_preview())

        self._status = ttk.Label(panel, text="Aucune image chargée.", wraplength=240)
        self._status.pack(anchor="w", pady=16)

        self._save_button = ttk.Button(
            panel, text="Enregistrer les 4 images…", command=self._save_dialog, state="disabled"
        )
        self._save_button.pack(fill="x")

    def _add_spinbox(
        self, panel: ttk.Frame, text: str, low: int, high: int, step: int
    ) -> tk.IntVar:
        ttk.Label(panel, text=text).pack(anchor="w", pady=(8, 0))
        var = tk.IntVar()
        spin = ttk.Spinbox(
            panel, from_=low, to=high, increment=step, textvariable=var, command=self._on_change
        )
        spin.pack(fill="x")
        spin.bind("<KeyRelease>", lambda _: self._on_change())
        return var

    def _add_scale(
        self, panel: ttk.Frame, text: str, low: float, high: float, fmt: str
    ) -> tk.DoubleVar:
        header = ttk.Label(panel)
        header.pack(anchor="w", pady=(8, 0))
        var = tk.DoubleVar()

        def show_value(*_: object) -> None:
            header.config(text=f"{text} : {fmt.format(var.get())}")

        show_value()
        var.trace_add("write", show_value)  # follow programmatic changes, not just drags
        ttk.Scale(
            panel, from_=low, to=high, variable=var, command=lambda _: self._on_change()
        ).pack(fill="x")
        return var

    def _sync_widgets_from_params(self) -> None:
        self._colors.set(self._params.colors)
        self._dpi.set(self._params.dpi)
        self._merge.set(self._params.merge_delta_e)
        self._min_region.set(self._params.min_region_ratio)

    # -- input ---------------------------------------------------------------

    def _open_dialog(self) -> None:
        path = filedialog.askopenfilename(
            title="Choisir une image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("Tous", "*.*")],
        )
        if path:
            self._load(Path(path))

    def _on_drop(self, event: "tk.Event[tk.Misc]") -> None:
        paths = self._root.tk.splitlist(event.data)  # type: ignore[attr-defined]
        if paths:
            self._load(Path(paths[0]))

    def _load(self, path: Path) -> None:
        try:
            self._controller.load_photo(path)
        except ValueError as exc:
            messagebox.showerror("Image illisible", str(exc))
            return
        self._status.config(text=f"Chargé : {path.name}")
        self._save_button.config(state="normal")
        self._schedule_preview()

    def _on_change(self) -> None:
        params = self._read_params()
        if params is not None:
            self._params = params
            self._schedule_preview()

    def _read_params(self) -> PatternParams | None:
        """Build params from the widgets, or ``None`` while a field holds a half-typed value."""
        try:
            return PatternParams(
                colors=max(2, int(self._colors.get())),
                dpi=max(10, int(self._dpi.get())),
                merge_delta_e=float(self._merge.get()),
                min_region_ratio=float(self._min_region.get()),
            )
        except (tk.TclError, ValueError):
            return None

    # -- rendering ---------------------------------------------------------------

    def _schedule_preview(self) -> None:
        if not self._controller.has_photo:
            return
        if self._debounce is not None:
            self._root.after_cancel(self._debounce)
        self._debounce = self._root.after(_DEBOUNCE_MS, self._start_preview)

    def _start_preview(self) -> None:
        self._debounce = None
        quality = next(q for q in PreviewQuality if q.label == self._quality.get())
        params = self._params
        self._status.config(text="Calcul de l'aperçu…")
        self._spawn("preview", lambda: self._controller.render_preview(params, quality))

    def _save_dialog(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Nom de base des fichiers", defaultextension="", initialfile="pattern"
        )
        if not path:
            return
        base = Path(path)
        params = self._params
        self._save_button.config(state="disabled")
        self._status.config(text="Génération des 4 images…")
        self._spawn("save", lambda: self._controller.save(params, base))

    def _spawn(self, kind: str, work: Callable[[], object]) -> None:
        self._token += 1
        token = self._token

        def run() -> None:
            try:
                result: object = work()
            except Exception as exc:  # reported on the Tk thread by _drain_results
                result = exc
            self._results.put(_Job(token, kind, result))

        threading.Thread(target=run, daemon=True).start()

    def _drain_results(self) -> None:
        try:
            while True:
                job = self._results.get_nowait()
                self._handle_result(job)
        except queue.Empty:
            pass
        self._root.after(_POLL_MS, self._drain_results)

    def _handle_result(self, job: _Job) -> None:
        if job.kind == "preview":
            if job.token != self._token:
                return  # a newer render is already on its way
            if isinstance(job.payload, Exception):
                self._status.config(text=f"Échec de l'aperçu : {job.payload}")
            elif isinstance(job.payload, Pattern):
                self._show_pattern(job.payload)
        elif job.kind == "save":
            self._save_button.config(state="normal")
            if isinstance(job.payload, Exception):
                messagebox.showerror("Échec de l'enregistrement", str(job.payload))
                self._status.config(text="Échec de l'enregistrement.")
            elif isinstance(job.payload, list):
                self._status.config(text=f"Enregistré : {job.payload[0].parent}")

    def _show_pattern(self, pattern: Pattern) -> None:
        self._render_into("preview", pattern.preview)
        self._render_into("outline", pattern.outline)
        self._status.config(text=f"{pattern.colors} couleurs dans le patron.")

    def _render_into(self, view: str, image: Image.Image) -> None:
        shrunk = image.copy()
        shrunk.thumbnail((_PREVIEW_MAX_PX, _PREVIEW_MAX_PX))
        tk_image = ImageTk.PhotoImage(shrunk)
        self._tk_images[view] = tk_image  # keep a reference or Tk drops the pixels
        self._views[view].config(image=tk_image)


def main() -> None:
    PatternPainterApp().run()


if __name__ == "__main__":
    main()
