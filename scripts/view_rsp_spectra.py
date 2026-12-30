#!/usr/bin/env python3
"""Standalone, read-only DESI RSP spectrum viewer (Tkinter + Matplotlib).

Dependencies: numpy, astropy, matplotlib; Tkinter for the interactive window.
Examples:
  python scripts/view_rsp_spectra.py
  python scripts/view_rsp_spectra.py library.fits --templates 0,3-7
  python scripts/view_rsp_spectra.py --templates 0-5 --offset 2 --scatter
  python scripts/view_rsp_spectra.py --templates 0,10,20 --save preview.png

Indices are zero-based FITS spectrum rows; ranges include both endpoints.
No smoothing, renormalization, resampling or scientific file writes are done.
ERROR is input spectral scatter, not the uncertainty on the template mean.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

DEFAULT_FILE = (Path(__file__).resolve().parents[1] / "data/processed/two_stage_d41/"
                "desi-d41ts-obs-cl-36.fits")


@dataclass
class Library:
    path: Path
    wave: np.ndarray
    flux: np.ndarray
    scatter: np.ndarray
    counts: np.ndarray
    parameters: np.ndarray
    members: np.ndarray | None

    @classmethod
    def read(cls, path):
        path = Path(path).expanduser().resolve()
        with fits.open(path, memmap=False) as h:
            flux = np.array(h[0].data, dtype=float)
            if flux.ndim != 2:
                raise ValueError("Expected a two-dimensional template × wavelength array.")
            hdr = h[0].header
            wave = hdr["CRVAL1"] + (np.arange(flux.shape[1]) + 1 - hdr.get("CRPIX1", 1)) * hdr["CDELT1"]
            scatter = np.array(h["ERROR"].data, dtype=float)
            counts = np.array(h["NCONTRIB"].data)
            parameters = h["PARAMETERS"].data.copy()
            members = h["MEMBERS"].data.copy() if "MEMBERS" in h else None
        if scatter.shape != flux.shape or counts.shape != flux.shape or len(parameters) != len(flux):
            raise ValueError("Inconsistent spectrum, ERROR, NCONTRIB or PARAMETERS shapes.")
        return cls(path, wave, flux, scatter, counts, parameters, members)

    def label(self, index):
        p = self.parameters[index]
        return (f"#{index}: Teff={10.0 ** float(p['TEFF']):.0f} K, "
                f"log g={p['LOGG']:.2f}, [Fe/H]={p['MET']:.2f}, α/Fe={p['ALPHAM']:.2f}")


def parse_indices(text, size):
    """Parse comma-separated rows and inclusive ranges, preserving order."""
    if text.strip().lower() == "all":
        return list(range(size))
    result = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise ValueError("Enter rows such as 0,3-7 or all.")
        if "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2:
                raise ValueError(f"Invalid range: {part}")
            first, last = map(int, pieces)
            if first > last:
                raise ValueError(f"Range must ascend: {part}")
            values = range(first, last + 1)
        else:
            values = [int(part)]
        for value in values:
            if not 0 <= value < size:
                raise ValueError(f"Template {value} outside 0–{size - 1}.")
            if value not in result:
                result.append(value)
    return result


def check_pair(observed, model):
    if observed.flux.shape != model.flux.shape or not np.array_equal(observed.wave, model.wave):
        raise ValueError("Model and observed libraries must have identical grids and shapes.")
    if not np.array_equal(observed.counts, model.counts):
        raise ValueError("Model and observed contributor counts differ.")
    if observed.members is None or model.members is None:
        raise ValueError("Both libraries need MEMBERS to verify model pairing.")
    for name in ("STAR_ID", "TARGETID", "INPUT", "cluster"):
        if not np.array_equal(observed.members[name], model.members[name]):
            raise ValueError(f"Model/observed membership differs in {name}.")


def draw_spectra(ax, library, indices, offset=0.0, scatter=False, model=None):
    if not np.isfinite(offset):
        raise ValueError("Offset must be finite.")
    if not indices:
        raise ValueError("Select at least one template.")
    ax.clear()
    for position, i in enumerate(indices):
        y = library.flux[i] + position * offset
        line, = ax.plot(library.wave, y, lw=.7, label=library.label(i))
        colour = line.get_color()
        if scatter:
            ax.fill_between(library.wave, y - library.scatter[i], y + library.scatter[i],
                            color=colour, alpha=.18, linewidth=0)
        unsupported = library.counts[i] == 0
        if unsupported.any():
            ax.plot(library.wave[unsupported], y[unsupported], "x", color=colour, ms=5)
        if model is not None:
            ax.plot(model.wave, model.flux[i] + position * offset, "--", color=colour, lw=.8)
    ax.set(xlabel="Stellar rest-frame air wavelength (Å)",
           ylabel="Stored normalized flux" + (" + display offset" if offset else ""),
           title=library.path.name)
    ax.grid(alpha=.18)
    ax.legend(fontsize=7, loc="best", ncol=1 if len(indices) < 8 else 2)
    notes = ["rows are zero-based", "× = NCONTRIB 0 (interpolated/unsupported)"]
    if scatter:
        notes.append("band = ±ERROR (input scatter, not error on mean)")
    if model is not None:
        notes.append("dashed = paired model")
    for artist in list(ax.figure.texts):
        artist.remove()
    ax.figure.text(.02, .015, " · ".join(notes), fontsize=8)
    ax.figure.tight_layout(rect=(0, .055, 1, 1))


def launch(library, indices, offset, scatter, model):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from matplotlib.backend_bases import key_press_handler
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure

    root = tk.Tk()
    root.title("DESI RSP spectra — read-only viewer")
    root.geometry("1250x780")
    state = {"library": library, "model": model}
    side = ttk.Frame(root, padding=8); side.pack(side="left", fill="y")
    panel = ttk.Frame(root); panel.pack(side="right", fill="both", expand=True)
    ttk.Label(side, text="Templates (Ctrl/Shift for groups)").pack(anchor="w")
    list_panel = ttk.Frame(side); list_panel.pack(fill="both", expand=True)
    listbox = tk.Listbox(list_panel, selectmode="extended", exportselection=False, width=57)
    listbox.pack(side="left", fill="both", expand=True)
    scrollbar = ttk.Scrollbar(list_panel, orient="vertical", command=listbox.yview)
    scrollbar.pack(side="right", fill="y"); listbox.configure(yscrollcommand=scrollbar.set)
    row_text = tk.StringVar(value=",".join(map(str, indices)))
    shift = tk.StringVar(value=str(offset)); show_scatter = tk.BooleanVar(value=scatter)
    status = tk.StringVar()
    fig = Figure(figsize=(9, 6)); ax = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, panel)
    # Reserve the toolbar before packing the expanding plot so navigation stays
    # visible even when the window is made smaller.
    toolbar = NavigationToolbar2Tk(canvas, panel, pack_toolbar=False)
    toolbar.pack(side="top", fill="x")
    toolbar.update()
    ttk.Label(panel, text="Zoom: click the magnifying glass, then drag a rectangle. "
              "Pan: use the hand. Home resets the view.", padding=4).pack(side="top", fill="x")
    ttk.Label(panel, textvariable=status, padding=4).pack(fill="x")
    plot_widget = canvas.get_tk_widget()
    plot_widget.pack(side="top", fill="both", expand=True)
    canvas.mpl_connect("key_press_event", lambda event: key_press_handler(event, canvas, toolbar))
    canvas.mpl_connect("button_press_event", lambda event: plot_widget.focus_set())

    def plot(*_):
        try:
            chosen = list(listbox.curselection())
            draw_spectra(ax, state["library"], chosen, float(shift.get()),
                         show_scatter.get(), state["model"])
            row_text.set(",".join(map(str, chosen)))
            status.set(f"{len(chosen)} template(s) | {state['library'].path} | Toolbar: zoom, pan, save")
            toolbar.update(); canvas.draw_idle()
        except ValueError as exc:
            status.set(str(exc))

    def select(chosen):
        listbox.selection_clear(0, "end")
        for i in chosen:
            listbox.selection_set(i)
        if chosen:
            listbox.see(chosen[0])
        plot()

    def populate(chosen):
        listbox.delete(0, "end")
        for i in range(len(state["library"].flux)):
            listbox.insert("end", state["library"].label(i))
        select(chosen)

    def apply_rows():
        try:
            select(parse_indices(row_text.get(), len(state["library"].flux)))
        except ValueError as exc:
            messagebox.showerror("Invalid template selection", str(exc), parent=root)

    def step(delta):
        chosen = list(listbox.curselection())
        i = ((chosen[0] if chosen else 0) + delta) % len(state["library"].flux)
        select([i])

    def open_file(as_model=False):
        path = filedialog.askopenfilename(parent=root, title="Open paired model" if as_model else "Open RSP library",
                                          initialdir=str(state["library"].path.parent),
                                          filetypes=[("FITS", "*.fits *.fits.gz"), ("All files", "*")])
        if not path:
            return
        try:
            loaded = Library.read(path)
            if as_model:
                check_pair(state["library"], loaded)
                state["model"] = loaded; plot()
            else:
                state.update(library=loaded, model=None); populate([0])
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Cannot open library", str(exc), parent=root)

    controls = ttk.Frame(side); controls.pack(fill="x", pady=6)
    ttk.Button(controls, text="Previous", command=lambda: step(-1)).pack(side="left")
    ttk.Button(controls, text="Next", command=lambda: step(1)).pack(side="left")
    ttk.Button(controls, text="All", command=lambda: select(list(range(len(state['library'].flux))))).pack(side="left")
    ttk.Label(side, text="Rows: e.g. 0,3-7 or all").pack(anchor="w")
    entry = ttk.Entry(side, textvariable=row_text); entry.pack(fill="x")
    entry.bind("<Return>", lambda _: apply_rows())
    ttk.Button(side, text="Plot rows", command=apply_rows).pack(fill="x")
    ttk.Label(side, text="Vertical offset per spectrum (display only)").pack(anchor="w", pady=(8, 0))
    offset_entry = ttk.Entry(side, textvariable=shift); offset_entry.pack(fill="x")
    offset_entry.bind("<Return>", plot)
    ttk.Checkbutton(side, text="Show ±ERROR spectral scatter", variable=show_scatter, command=plot).pack(anchor="w")
    ttk.Button(side, text="Redraw / reset view", command=plot).pack(fill="x", pady=4)
    ttk.Button(side, text="Open library…", command=open_file).pack(fill="x")
    ttk.Button(side, text="Overlay paired model…", command=lambda: open_file(True)).pack(fill="x")
    def clear_model():
        state["model"] = None; plot()
    ttk.Button(side, text="Remove model overlay", command=clear_model).pack(fill="x")
    listbox.bind("<<ListboxSelect>>", plot)
    populate(indices)
    root.mainloop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--templates", default="0", help="Zero-based rows, e.g. 0,3-7 or all")
    parser.add_argument("--offset", type=float, default=0, help="Vertical display offset per selected spectrum")
    parser.add_argument("--scatter", action="store_true", help="Shade ±ERROR (input spectral scatter)")
    parser.add_argument("--model", type=Path, help="Optional paired model FITS")
    parser.add_argument("--save", type=Path, help="Render to an image/PDF without opening Tkinter")
    args = parser.parse_args(argv)
    try:
        library = Library.read(args.file)
        indices = parse_indices(args.templates, len(library.flux))
        model = Library.read(args.model) if args.model else None
        if model is not None:
            check_pair(library, model)
        if not np.isfinite(args.offset):
            raise ValueError("Offset must be finite.")
        if args.save:
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib.figure import Figure
            fig = Figure(figsize=(12, 7)); ax = fig.add_subplot(111)
            draw_spectra(ax, library, indices, args.offset, args.scatter, model)
            fig.savefig(args.save, dpi=150)
            print(f"Saved {args.save}")
        else:
            launch(library, indices, args.offset, args.scatter, model)
    except Exception as exc:
        # Includes missing Tk/display support; do not obscure the actionable cause.
        parser.exit(1, f"Viewer error: {exc}\n")


if __name__ == "__main__":
    main()
