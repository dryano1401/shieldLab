"""
shieldLabDPKGUI.py  --  GUI launcher for shieldLabDPK.py (dose point kernels)

Builds the same command lines you would type for shieldLabDPK.py and runs
them, showing the output. Everything the GUI does is visible in the
"Command" box, so a run can be repeated from a terminal or copied into a
cluster script.
"""
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

SCRIPT_DIR = Path(__file__).resolve().parent
DPK_SCRIPT = SCRIPT_DIR / "shieldLabDPK.py"
sys.path.insert(0, str(SCRIPT_DIR))
import shieldLabDPK as dpk   # light import: opengate is only loaded when a simulation starts

MEDIA_DISPLAY = [
    ("water", "Water  (G4_WATER)"),
    ("soft_tissue", "Soft tissue, ICRP  (G4_TISSUE_SOFT_ICRP)"),
    ("lung", "Lung, ICRP  (G4_LUNG_ICRP)"),
    ("cortical_bone", "Cortical bone, ICRP  (G4_BONE_CORTICAL_ICRP)"),
]
COMPONENT_DISPLAY = [
    ("beta", "Beta spectrum"),
    ("electron", "Conversion + Auger electrons"),
    ("gamma", "Gamma + X-rays"),
]
PHYSICS_DISPLAY = [
    ("G4EmStandardPhysics_option4", "option4  (most accurate low-energy EM)  [default]"),
    ("G4EmStandardPhysics_option3", "option3"),
    ("G4EmLivermorePhysics", "Livermore"),
    ("G4EmPenelopePhysics", "Penelope"),
]

BG = "#1c2128"; BG2 = "#22272e"; BG3 = "#2d333b"; BORDER = "#444c56"; ACCENT = "#58a6ff"
FG = "#cdd9e5"; FG2 = "#8b949e"; GREEN = "#3fb950"; RED = "#f85149"; YELLOW = "#d29922"
F_UI = ("Segoe UI", 10); F_BOLD = ("Segoe UI", 10, "bold"); F_TITLE = ("Segoe UI", 14, "bold")
F_MONO = ("Consolas", 9)


# ─────────────────────────────────────────────────────────────────────────────
# Command building (no Tk here, so it can be tested without a display)
# ─────────────────────────────────────────────────────────────────────────────

def _int(text, name):
    try:
        v = int(float(str(text).replace(",", "").replace("_", "")))
    except ValueError:
        raise ValueError(f"{name}: '{text}' is not a number")
    if v <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return v


def _float(text, name):
    try:
        v = float(text)
    except ValueError:
        raise ValueError(f"{name}: '{text}' is not a number")
    if v <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return v


def collect_media(s):
    media = [m for m, _ in MEDIA_DISPLAY if s.get(f"medium_{m}")]
    extra = [x for x in str(s.get("extra_media", "")).replace(",", " ").split() if x]
    for x in extra:
        dpk.medium_to_g4(x)                     # raises ValueError with a clear message if unknown
    media += extra
    if not media:
        raise ValueError("Select at least one medium")
    return media


def build_command(s, action="run", python=None):
    """
    s: plain dict of settings (see DPKApp._settings). action: run | merge | info.
    Returns the argument list. Raises ValueError with a readable message.
    """
    py = python or sys.executable
    nuclide = str(s.get("nuclide", "")).strip()
    dpk.nuclide_to_icrp(nuclide)
    media = collect_media(s)
    out = str(s.get("output", "")).strip()
    if action == "info":
        return [py, "-u", str(DPK_SCRIPT), "info", "--nuclide", nuclide, "--media", *media,
                "--grid-scale", str(s.get("grid_scale", "auto")).strip() or "auto"]
    if not out:
        raise ValueError("Choose an output folder")
    author = str(s.get("author", "")).strip()
    if action == "merge":
        cmd = [py, "-u", str(DPK_SCRIPT), "merge", "--nuclide", nuclide, "--media", *media, "--output", out]
        if author:
            cmd += ["--author", author]
        if s.get("allow_partial"):
            cmd.append("--allow-partial")
        return cmd
    comps = [c for c, _ in COMPONENT_DISPLAY if s.get(f"comp_{c}")]
    if not comps:
        raise ValueError("Select at least one radiation component")
    workers = _int(s.get("workers", 1), "Worker processes")
    chunks_txt = str(s.get("chunks", "")).strip()
    chunks = _int(chunks_txt, "Chunks per case") if chunks_txt else workers
    cmd = [py, "-u", str(DPK_SCRIPT), "run", "--nuclide", nuclide, "--media", *media, "--components", *comps]
    for c in comps:
        cmd += [f"--n-{c}", str(_int(s.get(f"n_{c}"), f"Histories ({c})"))]
    cmd += ["--workers", str(workers), "--chunks", str(chunks), "--output", out,
            "--physics-list", s.get("physics_list", dpk.DEFAULT_PHYSICS_LIST),
            "--cut-mm", f"{_float(s.get('cut_mm', dpk.DEFAULT_CUT_MM), 'Production cut'):g}",
            "--margin-mm", f"{_float(s.get('margin_mm', dpk.DEFAULT_MARGIN_MM), 'Margin'):g}"]
    gs = str(s.get("grid_scale", "auto")).strip() or "auto"
    if gs != "auto":
        gs = f"{_float(gs, 'Grid scale'):g}"
    cmd += ["--grid-scale", gs]
    seed = str(s.get("case_seed", "")).strip()
    if seed:
        cmd += ["--case-seed", str(_int(seed, "Case seed"))]
    if author:
        cmd += ["--author", author]
    if s.get("allow_partial"):
        cmd.append("--allow-partial")
    if s.get("resume"):
        cmd.append("--resume")
    return cmd


def shown(cmd):
    return " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd)


# ─────────────────────────────────────────────────────────────────────────────
# Window
# ─────────────────────────────────────────────────────────────────────────────

class DPKApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Shield Lab — Dose Point Kernels")
        self.configure(bg=BG)
        self.geometry("1300x840")
        self.minsize(1100, 700)
        self._proc = None
        self._q = queue.Queue()
        self._vars()
        self._style()
        self._layout()
        self._refresh()
        self.after(100, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── state ────────────────────────────────────────────────────────────────
    def _vars(self):
        self.v = {
            "nuclide": tk.StringVar(value="Lu177"),
            "extra_media": tk.StringVar(value=""),
            "workers": tk.StringVar(value=str(max(1, (os.cpu_count() or 2) - 1))),
            "chunks": tk.StringVar(value=""),
            "case_seed": tk.StringVar(value=""),
            "physics": tk.StringVar(value=PHYSICS_DISPLAY[0][1]),
            "cut_mm": tk.StringVar(value=f"{dpk.DEFAULT_CUT_MM:g}"),
            "grid_scale": tk.StringVar(value="auto"),
            "margin_mm": tk.StringVar(value=f"{dpk.DEFAULT_MARGIN_MM:g}"),
            "output": tk.StringVar(value=str(Path("output") / "dpk_Lu177")),
            "author": tk.StringVar(value=""),
            "allow_partial": tk.BooleanVar(value=False),
            "resume": tk.BooleanVar(value=False),
        }
        for m, _ in MEDIA_DISPLAY:
            self.v[f"medium_{m}"] = tk.BooleanVar(value=(m == "water"))
        for c, _ in COMPONENT_DISPLAY:
            self.v[f"comp_{c}"] = tk.BooleanVar(value=True)
            self.v[f"n_{c}"] = tk.StringVar(value=str(dpk.DEFAULT_N[c]))
        for var in self.v.values():
            var.trace_add("write", lambda *_: self._refresh())

    def _settings(self):
        s = {k: var.get() for k, var in self.v.items()}
        s["physics_list"] = next((val for val, lab in PHYSICS_DISPLAY if lab == s["physics"]), dpk.DEFAULT_PHYSICS_LIST)
        return s

    # ── widgets ──────────────────────────────────────────────────────────────
    def _style(self):
        st = ttk.Style(self)
        st.theme_use("clam")
        st.configure("G.TCombobox", fieldbackground=BG3, background=BG3, foreground=FG, arrowcolor=FG2,
                     bordercolor=BORDER, lightcolor=BG3, darkcolor=BG3)
        st.map("G.TCombobox", fieldbackground=[("readonly", BG3)], foreground=[("readonly", FG)])

    def _section(self, parent, title):
        box = tk.LabelFrame(parent, text=f" {title} ", bg=BG2, fg=ACCENT, font=F_BOLD, bd=1, relief="solid",
                            highlightbackground=BORDER, padx=10, pady=6)
        box.pack(fill="x", padx=10, pady=(8, 0))
        return box

    def _entry(self, parent, key, width=14):
        return tk.Entry(parent, textvariable=self.v[key], width=width, bg=BG3, fg=FG, insertbackground=FG,
                        relief="flat", highlightthickness=1, highlightbackground=BORDER, font=F_UI)

    def _label(self, parent, text, fg=FG2, **kw):
        return tk.Label(parent, text=text, bg=parent["bg"], fg=fg, font=F_UI, **kw)

    def _hint(self, parent, text):
        lab = tk.Label(parent, text=text, bg=parent["bg"], fg=FG2, font=F_UI, justify="left", anchor="w", wraplength=520)
        lab.pack(fill="x", pady=(4, 0))
        return lab

    def _check(self, parent, key, text):
        return tk.Checkbutton(parent, text=text, variable=self.v[key], bg=parent["bg"], fg=FG, selectcolor=BG3,
                              activebackground=parent["bg"], activeforeground=FG, font=F_UI, anchor="w",
                              bd=0, highlightthickness=0)

    def _button(self, parent, text, cmd, bg=BG3, fg=FG):
        return tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg, activebackground=BORDER, activeforeground=FG,
                         relief="flat", font=F_BOLD, padx=12, pady=5, cursor="hand2")

    def _layout(self):
        hdr = tk.Frame(self, bg="#161b22")
        hdr.pack(fill="x")
        tk.Label(hdr, text="⚛  Shield Lab", font=F_TITLE, bg="#161b22", fg=ACCENT, padx=16, pady=10).pack(side="left")
        tk.Label(hdr, text="Dose point kernels · point source in a uniform medium, spherical shells",
                 font=F_UI, bg="#161b22", fg=FG2).pack(side="left")

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)
        left = tk.Frame(body, bg=BG, width=560)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        b = self._section(left, "Source")
        row = tk.Frame(b, bg=BG2); row.pack(fill="x")
        self._label(row, "Nuclide").pack(side="left")
        self._entry(row, "nuclide", 10).pack(side="left", padx=8)
        self._button(row, "Decay data, grid, media", lambda: self._start("info")).pack(side="left")
        self._hint(b, "Emissions come from ICRP 107. Beta-minus, conversion and Auger electrons, gamma and "
                      "X-rays are supported; positron and alpha emitters are refused.")

        b = self._section(left, "Media  (one kernel file each)")
        for m, lab in MEDIA_DISPLAY:
            self._check(b, f"medium_{m}", lab).pack(fill="x")
        row = tk.Frame(b, bg=BG2); row.pack(fill="x", pady=(4, 0))
        self._label(row, "Other Geant4 materials").pack(side="left")
        self._entry(row, "extra_media", 28).pack(side="left", padx=8)

        b = self._section(left, "Components and histories  (primaries per medium)")
        for c, lab in COMPONENT_DISPLAY:
            row = tk.Frame(b, bg=BG2); row.pack(fill="x", pady=1)
            cb = self._check(row, f"comp_{c}", lab); cb.config(width=30); cb.pack(side="left")
            self._entry(row, f"n_{c}", 14).pack(side="left")

        b = self._section(left, "Parallel run and seeds")
        row = tk.Frame(b, bg=BG2); row.pack(fill="x")
        self._label(row, "Worker processes").pack(side="left")
        self._entry(row, "workers", 5).pack(side="left", padx=(8, 16))
        self._label(row, "Chunks per case").pack(side="left")
        self._entry(row, "chunks", 5).pack(side="left", padx=8)
        row = tk.Frame(b, bg=BG2); row.pack(fill="x", pady=(4, 0))
        self._label(row, "Case seed").pack(side="left")
        self._entry(row, "case_seed", 12).pack(side="left", padx=8)
        self._hint(b, "Seed blank = a fixed seed derived from the case name, so a rerun reproduces exactly. "
                      "Chunks blank = one per worker; 5 or more chunks add the between-chunk uncertainty check.")

        b = self._section(left, "Physics and geometry")
        row = tk.Frame(b, bg=BG2); row.pack(fill="x")
        self._label(row, "EM physics list").pack(side="left")
        ttk.Combobox(row, textvariable=self.v["physics"], values=[lab for _, lab in PHYSICS_DISPLAY],
                     state="readonly", width=46, style="G.TCombobox").pack(side="left", padx=8)
        row = tk.Frame(b, bg=BG2); row.pack(fill="x", pady=(4, 0))
        self._label(row, "Production cut, mm").pack(side="left")
        self._entry(row, "cut_mm", 7).pack(side="left", padx=(8, 14))
        self._label(row, "Grid scale").pack(side="left")
        self._entry(row, "grid_scale", 6).pack(side="left", padx=(8, 14))
        self._label(row, "Margin, mm").pack(side="left")
        self._entry(row, "margin_mm", 6).pack(side="left", padx=8)

        b = self._section(left, "Output")
        row = tk.Frame(b, bg=BG2); row.pack(fill="x")
        self._entry(row, "output", 44).pack(side="left")
        self._button(row, "Browse", self._browse).pack(side="left", padx=8)
        row = tk.Frame(b, bg=BG2); row.pack(fill="x", pady=(4, 0))
        self._label(row, "Author (written into the file)").pack(side="left")
        self._entry(row, "author", 20).pack(side="left", padx=8)
        self._check(b, "resume", "Resume: keep finished chunks in this folder, run only the missing ones").pack(fill="x")
        self._check(b, "allow_partial", "Merge even if some chunks failed (result is marked partial)").pack(fill="x")

        bar = tk.Frame(right, bg=BG)
        bar.pack(fill="x", padx=10, pady=(10, 0))
        self.b_run = self._button(bar, "▶  Run", lambda: self._start("run"), bg="#238636", fg="white")
        self.b_run.pack(side="left")
        self.b_stop = self._button(bar, "■  Stop", self._stop, bg="#b62324", fg="white")
        self.b_stop.pack(side="left", padx=8)
        self._button(bar, "Merge finished chunks", lambda: self._start("merge")).pack(side="left")
        self._button(bar, "Plot kernel", self._plot).pack(side="left", padx=8)
        self.l_status = tk.Label(bar, text="idle", bg=BG, fg=FG2, font=F_UI)
        self.l_status.pack(side="right")

        self._label(right, "Command", fg=FG2).pack(anchor="w", padx=10, pady=(8, 0))
        self.t_cmd = tk.Text(right, height=5, bg=BG3, fg=FG, font=F_MONO, relief="flat", wrap="word")
        self.t_cmd.pack(fill="x", padx=10)
        self.l_est = tk.Label(right, text="", bg=BG, fg=YELLOW, font=F_UI, anchor="w", justify="left", wraplength=700)
        self.l_est.pack(fill="x", padx=10, pady=(2, 0))
        self._label(right, "Output", fg=FG2).pack(anchor="w", padx=10, pady=(6, 0))
        self.t_log = scrolledtext.ScrolledText(right, bg="#0d1117", fg=FG, font=F_MONO, relief="flat", wrap="none")
        self.t_log.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.t_log.tag_config("err", foreground=RED)
        self.t_log.tag_config("ok", foreground=GREEN)
        self.t_log.tag_config("info", foreground=ACCENT)

    # ── behaviour ────────────────────────────────────────────────────────────
    def _refresh(self):
        if not hasattr(self, "t_cmd"):
            return
        try:
            cmd = build_command(self._settings(), "run")
            text, problem = shown(cmd), ""
        except ValueError as exc:
            text, problem = "", str(exc)
        self.t_cmd.config(state="normal")
        self.t_cmd.delete("1.0", "end")
        self.t_cmd.insert("1.0", text or f"(not ready: {problem})")
        self.t_cmd.config(state="disabled")
        est = ""
        if text:
            s = self._settings()
            try:
                n_media = len(collect_media(s))
                total = sum(_int(s[f"n_{c}"], c) for c, _ in COMPONENT_DISPLAY if s[f"comp_{c}"]) * n_media
                est = f"{total:,.0f} primaries in total over {n_media} medium/media. " \
                      f"Start with a small run to measure the speed of this machine."
            except ValueError:
                pass
        self.l_est.config(text=est)

    def _browse(self):
        d = filedialog.askdirectory(title="Output folder")
        if d:
            self.v["output"].set(d)

    def _emit(self, text, tag=None):
        self.t_log.insert("end", text, tag)
        self.t_log.see("end")

    def _start(self, action):
        if self._proc is not None:
            messagebox.showinfo("Busy", "A run is already in progress.")
            return
        try:
            cmd = build_command(self._settings(), action)
        except ValueError as exc:
            messagebox.showerror("Cannot start", str(exc))
            return
        self._emit(f"\n$ {shown(cmd)}\n", "info")
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kw["start_new_session"] = True          # own process group, so Stop also ends the chunk processes
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                          bufsize=1, cwd=str(SCRIPT_DIR), **kw)
        except OSError as exc:
            self._emit(f"could not start: {exc}\n", "err")
            self._proc = None
            return
        self.l_status.config(text=f"running: {action}", fg=YELLOW)
        threading.Thread(target=self._reader, args=(self._proc,), daemon=True).start()

    def _reader(self, proc):
        for line in proc.stdout:
            self._q.put(("line", line))
        self._q.put(("done", proc.wait()))

    def _poll(self):
        try:
            while True:
                kind, val = self._q.get_nowait()
                if kind == "line":
                    tag = "err" if ("✗" in val or "Error" in val or "Traceback" in val) else ("ok" if " OK " in val else None)
                    self._emit(val, tag)
                else:
                    self._proc = None
                    ok = (val == 0)
                    self._emit(f"[finished, exit code {val}]\n", "ok" if ok else "err")
                    self.l_status.config(text="finished" if ok else f"failed (exit {val})", fg=GREEN if ok else RED)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _stop(self):
        proc = self._proc
        if proc is None:
            return
        self._emit("[stopping...]\n", "err")
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass

    def _on_close(self):
        if self._proc is not None and not messagebox.askyesno("Quit", "A run is in progress. Stop it and quit?"):
            return
        self._stop()
        self.destroy()

    def _plot(self):
        out = Path(self.v["output"].get())
        if not out.is_absolute():
            out = SCRIPT_DIR / out
        files = sorted(out.glob("dpk_*.json"))
        files = [f for f in files if not f.name.endswith("_report.json")]
        if not files:
            messagebox.showinfo("Nothing to plot", f"No dpk_*.json kernel files in\n{out}")
            return
        try:
            import matplotlib
            matplotlib.use("TkAgg")
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError:
            messagebox.showerror("matplotlib missing", "Install matplotlib to plot kernels.")
            return
        fig, axes = plt.subplots(1, len(files), figsize=(6.2 * len(files), 4.8), squeeze=False)
        for ax, f in zip(axes[0], files):
            k = json.loads(f.read_text())
            r_out = np.array(k["outer_radius"])
            r_mid = 0.5 * (r_out + np.concatenate(([0.0], r_out[:-1])))
            total = np.zeros(r_out.size)
            for c, vals in k["components"].items():
                d = np.array(vals)
                total += d
                ax.loglog(r_mid[d > 0], d[d > 0], lw=1.2, label=c)
            ax.loglog(r_mid[total > 0], total[total > 0], "k--", lw=1.0, label="total")
            ax.set_xlabel("shell mid radius, mm")
            ax.set_ylabel(f"absorbed dose, {k['dose_unit']}")
            ax.set_title(f"{k['nuclide']} in {k['medium']} ({k['medium_density_g_per_ml']:g} g/mL)")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend()
        fig.tight_layout()
        plt.show(block=False)


def main():
    DPKApp().mainloop()


if __name__ == "__main__":
    main()
