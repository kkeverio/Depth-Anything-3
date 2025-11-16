from __future__ import annotations

import glob
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from depth_anything_3.api import DepthAnything3
from depth_anything_3.slam.native import NativePoseSolver
from depth_anything_3.slam.viewer import TrajectoryViewer


@dataclass
class FrameObservation:
    idx: int
    image_path: str
    image: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray
    keypoints: list[cv2.KeyPoint] | None = None
    descriptors: np.ndarray | None = None


@dataclass
class SLAMResult:
    poses: np.ndarray
    frame_paths: List[str]
    output_dir: Path


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm", ".m4v"}


class DepthAnythingSLAM:
    """Run a lightweight SLAM pipeline using DA3 depth predictions."""

    def __init__(
        self,
        model_dir: str,
        device: str = "cuda",
        max_features: int = 2000,
        match_ratio: float = 0.65,
        min_correspondences: int = 30,
        min_depth: float = 1e-3,
    ) -> None:
        self.model_dir = model_dir
        self.device = torch.device(device)
        self.model = DepthAnything3.from_pretrained(model_dir).to(device=self.device)
        self.model.eval()
        self.detector = cv2.ORB_create(nfeatures=max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.match_ratio = match_ratio
        self.min_correspondences = min_correspondences
        self.min_depth = min_depth
        self.pose_solver = NativePoseSolver()

    def run(self, input_path: str, output_dir: str, process_res: int = 504) -> SLAMResult:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        image_paths = self._gather_inputs(Path(input_path), out_dir)
        if not image_paths:
            raise FileNotFoundError(f"No frames could be prepared from {input_path}")

        prediction = self.model.inference(image_paths, process_res=process_res)

        processed_images = prediction.processed_images
        depths = prediction.depth
        intrinsics = prediction.intrinsics
        if processed_images is None or depths is None:
            raise RuntimeError("Model did not return processed images or depth maps")
        if intrinsics is None:
            intrinsics = self._default_intrinsics(processed_images)

        frames = [
            FrameObservation(
                idx=i,
                image_path=image_paths[i],
                image=processed_images[i],
                depth=depths[i],
                intrinsics=intrinsics[i],
            )
            for i in range(len(image_paths))
        ]

        poses = [np.eye(4, dtype=np.float64)]

        for i in range(len(frames) - 1):
            frame_a = frames[i]
            frame_b = frames[i + 1]
            rel = self._estimate_relative_pose(frame_a, frame_b)
            if rel is None:
                rel = np.eye(4)
            poses.append(poses[-1] @ rel)

        poses_array = np.stack(poses)
        np.save(out_dir / "poses.npy", poses_array)
        self._save_json(out_dir / "poses.json", poses_array, image_paths)

        viewer = TrajectoryViewer(poses_array)
        viewer.save_png(out_dir / "trajectory.png")
        viewer.save_pdf(out_dir / "trajectory.pdf")

        return SLAMResult(poses=poses_array, frame_paths=image_paths, output_dir=out_dir)

    def _estimate_relative_pose(self, frame_a: FrameObservation, frame_b: FrameObservation) -> np.ndarray | None:
        if frame_a.descriptors is None:
            frame_a.keypoints, frame_a.descriptors = self._extract_features(frame_a.image)
        if frame_b.descriptors is None:
            frame_b.keypoints, frame_b.descriptors = self._extract_features(frame_b.image)

        if frame_a.descriptors is None or frame_b.descriptors is None:
            return None

        matches = self.matcher.knnMatch(frame_a.descriptors, frame_b.descriptors, k=2)
        good = []
        for pair in matches:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.match_ratio * n.distance:
                good.append(m)

        if len(good) < self.min_correspondences:
            return None

        src_pts, dst_pts = self._build_correspondences(frame_a, frame_b, good)
        if src_pts.size == 0 or src_pts.shape[0] < self.min_correspondences:
            return None

        solved = self.pose_solver.estimate_pose(src_pts, dst_pts)
        if solved is None:
            return None
        rotation, translation = solved
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation
        return transform

    def _extract_features(self, image: np.ndarray):
        image_u8 = self._to_uint8(image)
        gray = cv2.cvtColor(image_u8, cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        return keypoints, descriptors

    def _gather_inputs(self, input_path: Path, out_dir: Path) -> list[str]:
        if input_path.is_dir():
            return self._gather_images_from_directory(input_path)
        if input_path.is_file() and input_path.suffix.lower() in VIDEO_EXTENSIONS:
            frame_dir = out_dir / "frames"
            return self._extract_frames_from_video(input_path, frame_dir)
        raise FileNotFoundError(f"Unsupported input path: {input_path}")

    @staticmethod
    def _gather_images_from_directory(directory: Path) -> list[str]:
        image_paths = sorted(
            [
                p
                for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp")
                for p in glob.glob(str(directory / ext))
            ]
        )
        return image_paths

    def _extract_frames_from_video(self, video_path: Path, frame_dir: Path) -> list[str]:
        if frame_dir.exists():
            shutil.rmtree(frame_dir)
        frame_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        frame_paths: list[str] = []
        index = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_path = frame_dir / f"frame_{index:05d}.png"
            imageio.imwrite(frame_path, rgb)
            frame_paths.append(str(frame_path))
            index += 1

        cap.release()

        if not frame_paths:
            raise RuntimeError(f"No frames decoded from video: {video_path}")
        return frame_paths

    def _build_correspondences(self, frame_a: FrameObservation, frame_b: FrameObservation, matches):
        fx_a, fy_a, cx_a, cy_a = self._intrinsics_to_params(frame_a.intrinsics)
        fx_b, fy_b, cx_b, cy_b = self._intrinsics_to_params(frame_b.intrinsics)

        src_points = []
        dst_points = []
        depth_a = frame_a.depth
        depth_b = frame_b.depth

        for match in matches:
            kp_a = frame_a.keypoints[match.queryIdx]
            kp_b = frame_b.keypoints[match.trainIdx]
            u_a, v_a = int(round(kp_a.pt[0])), int(round(kp_a.pt[1]))
            u_b, v_b = int(round(kp_b.pt[0])), int(round(kp_b.pt[1]))
            if not self._in_bounds(depth_a, v_a, u_a) or not self._in_bounds(depth_b, v_b, u_b):
                continue

            za = depth_a[v_a, u_a]
            zb = depth_b[v_b, u_b]
            if not np.isfinite(za) or not np.isfinite(zb) or za < self.min_depth or zb < self.min_depth:
                continue

            xa = (u_a - cx_a) / fx_a * za
            ya = (v_a - cy_a) / fy_a * za
            xb = (u_b - cx_b) / fx_b * zb
            yb = (v_b - cy_b) / fy_b * zb

            src_points.append([xa, ya, za])
            dst_points.append([xb, yb, zb])

        return np.array(src_points, dtype=np.float64), np.array(dst_points, dtype=np.float64)

    @staticmethod
    def _intrinsics_to_params(intr: np.ndarray) -> tuple[float, float, float, float]:
        fx = intr[0, 0]
        fy = intr[1, 1]
        cx = intr[0, 2]
        cy = intr[1, 2]
        return fx, fy, cx, cy

    @staticmethod
    def _in_bounds(depth: np.ndarray, v: int, u: int) -> bool:
        h, w = depth.shape[:2]
        return 0 <= v < h and 0 <= u < w

    @staticmethod
    def _default_intrinsics(images: np.ndarray) -> np.ndarray:
        intr_list = []
        for img in images:
            h, w = img.shape[:2]
            f = max(h, w)
            intr = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float32)
            intr_list.append(intr)
        return np.stack(intr_list)

    @staticmethod
    def _save_json(path: Path, poses: np.ndarray, image_paths: list[str]) -> None:
        records = []
        for idx, (pose, img) in enumerate(zip(poses, image_paths)):
            record = {
                "frame": idx,
                "image": img,
                "pose": pose.tolist(),
            }
            records.append(record)
        with path.open("w", encoding="utf-8") as f:
            json.dump({"frames": records}, f, indent=2)

    @staticmethod
    def _to_uint8(image: np.ndarray) -> np.ndarray:
        if image.dtype == np.uint8:
            return image
        return np.clip(image * (255.0 if image.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)


__all__ = ["DepthAnythingSLAM", "SLAMResult"]
