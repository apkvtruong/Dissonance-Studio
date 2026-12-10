# Build the Windows app:  python -m PyInstaller --noconfirm --clean DissonanceStudio.spec
from PyInstaller.utils.hooks import collect_data_files

a = Analysis(
    ["dissonance_studio.py"],
    datas=collect_data_files("qtawesome") + collect_data_files("pyqtgraph")
          + [("dissonance/*.py", "dissonance"), ("samples/*.wav", "samples")],
    excludes=["tkinter", "matplotlib", "PyQt5", "PyQt6", "PySide2"],
)
# Import the app's own modules from the .py files above rather than the archive, so they
# have real paths: Numba only caches compiled kernels when it can find the source file.
a.pure = [m for m in a.pure if m[0] != "dissonance" and not m[0].startswith("dissonance.")]

pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="DissonanceStudio", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="DissonanceStudio")
