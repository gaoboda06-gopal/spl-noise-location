"""
spl_figures.py: figure size, fonts and export for the SPL Letter, plus a resolution check.

Prof. Gong's figure rules (11/11):
  * axis scales and ticks clear and legible
  * at least 300 DPI, uncompressed or lossless raster: PNG or TIFF
  * schematics drawn or refined by you (this file only handles data plots)
Prof. Gong (11/13): vector originals where possible, plus PNG/TIFF at >= 300 dpi (higher for line art).

Use in a notebook:
    import spl_figures as SF
    SF.apply_style()
    fig, ax = SF.new_figure("single", height_in=2.2)   # exact printed size
    ...plot...
    SF.save(fig, "fig2_location_contrast")             # vector PDF + PNG + TIFF (600 DPI)
    SF.check_folder("figures")                         # prints size and DPI of every PNG/TIFF

In Word: insert the PNG at 100 % scale (3.5 in for one column, 7.16 in for two), at the top of a column,
with image compression switched off (File > Options > Advanced). Keep the PDF and TIFF for submission.
"""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt

# IEEE two-column page: one column 3.5 in (88.9 mm), full width 7.16 in (181.9 mm)
WIDTH_IN = {"single": 3.5, "double": 7.16}
DPI = 600            # line art; never below 300
OUT_DIR = "figures"


def apply_style():
    """Fonts 8-9 pt at printed size, readable ticks, no clutter."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.grid": True, "grid.linewidth": 0.3, "grid.alpha": 0.4,
        "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": DPI,
        "pdf.fonttype": 42, "ps.fonttype": 42,     # embed TrueType fonts in vector files
        "figure.dpi": 150,
    })


def new_figure(width="single", height_in=2.2, ncols=1, nrows=1, **kw):
    """Figure created at its exact printed size, so 8 pt stays 8 pt in the PDF."""
    fig, ax = plt.subplots(nrows, ncols, figsize=(WIDTH_IN[width], height_in),
                           constrained_layout=True, **kw)
    return fig, ax


def save(fig, name, out_dir=OUT_DIR, tiff=True, vector=True):
    """Vector PDF original (fonts embedded), PNG (lossless, for Word) and an uncompressed TIFF copy,
    the rasters at 600 DPI, white background."""
    os.makedirs(out_dir, exist_ok=True)
    paths = [os.path.join(out_dir, name + ".png")]
    fig.savefig(paths[0], dpi=DPI, facecolor="white")
    if vector:
        paths.append(os.path.join(out_dir, name + ".pdf"))
        fig.savefig(paths[-1], facecolor="white")
    if tiff:
        paths.append(os.path.join(out_dir, name + ".tif"))
        fig.savefig(paths[-1], dpi=DPI, facecolor="white", pil_kwargs={"compression": "raw"})
    for p in paths:
        print("saved", p)
    return paths


def check_folder(folder=OUT_DIR, latex_width_in=None):
    """Pixel size, stored DPI and printed width of every PNG/TIFF.

    'effective DPI' assumes the figure is printed at the width it was made for
    (3.5 in for one column, 7.16 in for two). Pass latex_width_in to override.
    """
    from PIL import Image
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".tif", ".tiff")))
    if not files:
        print("no PNG/TIFF files in", folder)
        return
    for f in files:
        with Image.open(os.path.join(folder, f)) as im:
            w, h = im.size
            dpi = float(im.info.get("dpi", (0, 0))[0])   # TIFF stores a fraction; PNG a float
            comp = im.info.get("compression", "-")
        made_in = w / dpi if dpi else float("nan")
        target = latex_width_in or (3.5 if made_in <= 4.5 else 7.16)
        eff = w / target
        ok = "OK" if eff >= 300 else "TOO LOW"
        print(f"{f:40s} {w:5d} x {h:5d} px | stored {dpi:5.0f} dpi | made {made_in:4.2f} in wide | "
              f"printed at {target:4.2f} in -> {eff:5.0f} dpi {ok} | compression {comp}")
