from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Tuple
import numpy as np


class NativePoseSolver:
    """Wrapper around the C++ Horn alignment implementation."""

    def __init__(self) -> None:
        self._lib = self._load_library()
        self._configure_signatures()

    def _load_library(self) -> ctypes.CDLL:
        source_path = Path(__file__).with_name("native_pose_solver.cpp")
        build_dir = Path(__file__).with_name("build")
        build_dir.mkdir(exist_ok=True)
        lib_path = build_dir / "libnative_pose_solver.so"

        if not lib_path.exists() or lib_path.stat().st_mtime < source_path.stat().st_mtime:
            cmd = [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(source_path),
                "-o",
                str(lib_path),
            ]
            try:
                subprocess.run(cmd, check=True, cwd=build_dir)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    "Failed to build native pose solver. Please ensure g++ is installed"
                ) from exc

        return ctypes.CDLL(str(lib_path))

    def _configure_signatures(self) -> None:
        self._lib.estimate_pose.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_longlong,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.estimate_pose.restype = ctypes.c_bool

    def estimate_pose(
        self, src_pts: np.ndarray, dst_pts: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray] | None:
        src = np.ascontiguousarray(src_pts, dtype=np.float64)
        dst = np.ascontiguousarray(dst_pts, dtype=np.float64)
        if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
            raise ValueError("Point arrays must have shape (N, 3)")

        num = src.shape[0]
        if num < 3:
            return None

        rotation = np.zeros((9,), dtype=np.float64)
        translation = np.zeros((3,), dtype=np.float64)

        ok = self._lib.estimate_pose(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_longlong(num),
            rotation.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            translation.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if not ok:
            return None

        return rotation.reshape(3, 3), translation


__all__ = ["NativePoseSolver"]
