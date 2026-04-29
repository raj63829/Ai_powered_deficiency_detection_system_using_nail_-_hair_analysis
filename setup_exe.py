"""
Setup script for creating Windows executable using cx_Freeze
Usage: python setup_exe.py build
"""

from cx_Freeze import setup, Executable
import sys

build_exe_options = {
    "packages": [
        "PyQt6",
        "numpy",
        "PIL",
        "tensorflow",
        "sklearn",
        "matplotlib",
        "seaborn",
        "pyttsx3",
        "cv2"
    ],
    "include_files": [
        ("models/", "models/"),
        ("results/", "results/")
    ],
    "excludes": [
        "tkinter",
        "unittest",
        "email",
        "html",
        "http",
        "urllib",
        "xml"
    ]
}

base = None
if sys.platform == "win32":
    base = "Win32GUI"

setup(
    name="DeficiencyDetection",
    version="1.0",
    description="AI-Powered Deficiency Detection System",
    options={"build_exe": build_exe_options},
    executables=[
        Executable(
            "main.py",
            base=base,
            target_name="DeficiencyDetection.exe",
            icon=None
        )
    ]
)
