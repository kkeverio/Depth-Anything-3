from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d


class TrajectoryViewer:
    def __init__(self, poses: np.ndarray) -> None:
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError("Poses must have shape (N, 4, 4)")
        self.poses = poses

    def as_points(self) -> np.ndarray:
        return self.poses[:, :3, 3]

    def show(self) -> None:
        o3d.visualization.draw_geometries(self._build_geometries(), window_name="DA3 SLAM Trajectory")

    def save_png(self, path: Path | str) -> None:
        pts = self.as_points()
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], marker="o", linewidth=1.5)
        ax.set_title("Depth Anything 3 SLAM Trajectory")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)

    def save_pdf(self, path: Path | str) -> None:
        pts = self.as_points()
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], marker="o", linewidth=1.5)
        ax.set_title("Depth Anything 3 SLAM Trajectory")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)

    def _build_geometries(self):
        pts = o3d.utility.Vector3dVector(self.as_points())
        lines = [[i, i + 1] for i in range(len(self.poses) - 1)]
        colors = [[0.1, 0.6, 0.9] for _ in lines]
        line_set = o3d.geometry.LineSet(points=pts, lines=o3d.utility.Vector2iVector(lines))
        line_set.colors = o3d.utility.Vector3dVector(colors)
        frames = []
        for pose in self.poses[:: max(1, len(self.poses) // 10)]:
            frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
            frame.transform(pose)
            frames.append(frame)
        return [line_set, *frames]


__all__ = ["TrajectoryViewer"]
