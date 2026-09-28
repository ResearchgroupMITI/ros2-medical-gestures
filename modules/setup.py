
"""
setup.py
--------
Setup script for mediapipe_model Python package.
"""
from setuptools import setup

setup(
    name="mediapipe_model",
    version="0.0.1",
    package_dir={
        "keypoint_classifier": "model/keypoint_classifier",
        "point_history_classifier": "model/point_history_classifier",
        "cvfpscalc": "utils",
    },
    packages=["keypoint_classifier", "point_history_classifier", "cvfpscalc"],
)