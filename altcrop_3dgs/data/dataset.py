"""Unified multi-view crop dataset loader (Nerfstudio transforms.json + COLMAP sparse/0).

Supports:
- Plant-NeRFs (transforms.json + images[_2/_4/_8] + colmap/sparse/0)
- UAV3DCrop (RTK metric transforms.json + images + sparse_pc.ply + optional depth)
- GaussianPlant (COLMAP sparse/0 + images + masks + branch/leaf GT PLYs)
- Plant3D / SynthPlant3D / custom ArUco multi-view captures (COLMAP sparse/0 + color/depth/mask)
"""

from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from plyfile import PlyData
except ImportError:
    PlyData = None


@dataclass
class CameraFrame:
    image_path: str
    width: int
    height: int
    K: np.ndarray  # (3, 3) float32 intrinsics at loaded resolution
    w2c: np.ndarray  # (4, 4) float32 OpenCV world-to-camera matrix (normalized scene coords)
    c2w: np.ndarray  # (4, 4) float32 OpenCV camera-to-world matrix (normalized scene coords)
    mask_path: Optional[str] = None
    depth_path: Optional[str] = None
    dist_coeffs: Optional[np.ndarray] = None  # (5,) [k1, k2, p1, p2, k3] if undistort needed
    name: str = ""


def _qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def load_ply_xyz_rgb(ply_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load XYZ (N,3) float32 and RGB (N,3) float32 in [0,1] from a .ply file."""
    ply_path = Path(ply_path)
    if PlyData is not None:
        ply = PlyData.read(str(ply_path))
        v = ply["vertex"]
        xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
        props = set(v.data.dtype.names or ())
        if {"red", "green", "blue"}.issubset(props):
            rgb = np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.float32)
            if rgb.max() > 1.0:
                rgb /= 255.0
        else:
            rgb = np.full_like(xyz, 0.5, dtype=np.float32)
        return xyz, np.clip(rgb, 0.0, 1.0)

    # Pure-NumPy fallback for binary_little_endian / ascii PLY when plyfile is absent
    PLY_TYPES = {
        "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
        "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
        "ushort": "u2", "uint16": "u2", "short": "i2", "int16": "i2",
        "uint": "u4", "uint32": "u4", "int": "i4", "int32": "i4",
    }
    with open(ply_path, "rb") as f:
        fmt = "ascii"
        n_verts = 0
        in_vertex = False
        fields = []
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = (parts[1] == "vertex")
                if in_vertex:
                    n_verts = int(parts[2])
            elif in_vertex and line.startswith("property "):
                parts = line.split()
                if parts[1] != "list":
                    fields.append((parts[2], "<" + PLY_TYPES.get(parts[1], "f4")))
            elif line == "end_header":
                break
        if fmt == "binary_little_endian":
            arr = np.fromfile(f, dtype=np.dtype(fields), count=n_verts)
            xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float32)
            names = set(arr.dtype.names or ())
            if {"red", "green", "blue"}.issubset(names):
                rgb = np.stack([arr["red"], arr["green"], arr["blue"]], axis=-1).astype(np.float32)
                if rgb.max() > 1.0:
                    rgb /= 255.0
            else:
                rgb = np.full_like(xyz, 0.5, dtype=np.float32)
            return xyz, np.clip(rgb, 0.0, 1.0)
        raise ImportError("Install plyfile to read non-binary_little_endian PLY files: pip install plyfile")


def _read_next_bytes(fid, num_bytes: int, fmt: str):
    data = fid.read(num_bytes)
    return struct.unpack("<" + fmt, data)


def load_colmap_points3d(sparse_dir: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load COLMAP points3D.bin or points3D.txt -> (xyz float32, rgb float32 [0,1])."""
    sparse_dir = Path(sparse_dir)
    bin_path = sparse_dir / "points3D.bin"
    txt_path = sparse_dir / "points3D.txt"
    if bin_path.exists():
        xyzs, rgbs = [], []
        with open(bin_path, "rb") as fid:
            num_points = _read_next_bytes(fid, 8, "Q")[0]
            for _ in range(num_points):
                props = _read_next_bytes(fid, 43, "QdddBBBd")
                xyzs.append(props[1:4])
                rgbs.append(props[4:7])
                track_len = _read_next_bytes(fid, 8, "Q")[0]
                fid.seek(8 * track_len, os.SEEK_CUR)
        xyz = np.asarray(xyzs, dtype=np.float32)
        rgb = np.asarray(rgbs, dtype=np.float32) / 255.0
        return xyz, rgb
    if txt_path.exists():
        xyzs, rgbs = [], []
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                xyzs.append([float(parts[1]), float(parts[2]), float(parts[3])])
                rgbs.append([float(parts[4]), float(parts[5]), float(parts[6])])
        xyz = np.asarray(xyzs, dtype=np.float32)
        rgb = np.asarray(rgbs, dtype=np.float32) / 255.0
        return xyz, rgb
    raise FileNotFoundError(f"Neither points3D.bin nor points3D.txt found in {sparse_dir}")


def _read_colmap_cameras(sparse_dir: Path) -> Dict[int, dict]:
    MODEL_ID_PARAMS = {
        0: ("SIMPLE_PINHOLE", 3),
        1: ("PINHOLE", 4),
        2: ("SIMPLE_RADIAL", 4),
        3: ("RADIAL", 5),
        4: ("OPENCV", 8),
        5: ("OPENCV_FISHEYE", 8),
        6: ("FULL_OPENCV", 12),
    }
    cams: Dict[int, dict] = {}
    bin_path = sparse_dir / "cameras.bin"
    txt_path = sparse_dir / "cameras.txt"
    if bin_path.exists():
        with open(bin_path, "rb") as fid:
            num_cams = _read_next_bytes(fid, 8, "Q")[0]
            for _ in range(num_cams):
                cam_id, model_id, width, height = _read_next_bytes(fid, 24, "iiQQ")
                model_name, num_params = MODEL_ID_PARAMS[model_id]
                params = np.array(_read_next_bytes(fid, 8 * num_params, "d" * num_params), dtype=np.float64)
                cams[cam_id] = {"model": model_name, "w": int(width), "h": int(height), "params": params}
    elif txt_path.exists():
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                cam_id = int(parts[0])
                cams[cam_id] = {
                    "model": parts[1],
                    "w": int(parts[2]),
                    "h": int(parts[3]),
                    "params": np.array([float(x) for x in parts[4:]], dtype=np.float64),
                }
    else:
        raise FileNotFoundError(f"No cameras.bin or cameras.txt in {sparse_dir}")
    return cams


def _read_colmap_images(sparse_dir: Path) -> List[dict]:
    imgs: List[dict] = []
    bin_path = sparse_dir / "images.bin"
    txt_path = sparse_dir / "images.txt"
    if bin_path.exists():
        with open(bin_path, "rb") as fid:
            num_imgs = _read_next_bytes(fid, 8, "Q")[0]
            for _ in range(num_imgs):
                props = _read_next_bytes(fid, 64, "idddddddi")
                img_id = props[0]
                qvec = np.array(props[1:5], dtype=np.float64)
                tvec = np.array(props[5:8], dtype=np.float64)
                cam_id = props[8]
                chars = []
                while True:
                    c = fid.read(1)
                    if c == b"\x00" or not c:
                        break
                    chars.append(c)
                name = b"".join(chars).decode("utf-8")
                num_pts2d = _read_next_bytes(fid, 8, "Q")[0]
                fid.seek(24 * num_pts2d, os.SEEK_CUR)
                imgs.append({"id": img_id, "qvec": qvec, "tvec": tvec, "cam_id": cam_id, "name": name})
    elif txt_path.exists():
        with open(txt_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        for i in range(0, len(lines), 2):
            parts = lines[i].split()
            imgs.append(
                {
                    "id": int(parts[0]),
                    "qvec": np.array([float(x) for x in parts[1:5]], dtype=np.float64),
                    "tvec": np.array([float(x) for x in parts[5:8]], dtype=np.float64),
                    "cam_id": int(parts[8]),
                    "name": " ".join(parts[9:]),
                }
            )
    else:
        raise FileNotFoundError(f"No images.bin or images.txt in {sparse_dir}")
    imgs.sort(key=lambda x: x["name"])
    return imgs


def _camera_to_K_and_dist(cam: dict) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    m = cam["model"]
    p = cam["params"]
    if m == "SIMPLE_PINHOLE":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        dist = None
    elif m == "PINHOLE":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        dist = None
    elif m == "SIMPLE_RADIAL":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        dist = np.array([p[3], 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    elif m == "RADIAL":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        dist = np.array([p[3], p[4], 0.0, 0.0, 0.0], dtype=np.float64)
    elif m == "OPENCV":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        dist = np.array([p[4], p[5], p[6], p[7], 0.0], dtype=np.float64)
    else:
        fx, fy = p[0], p[1] if len(p) > 3 else p[0]
        cx, cy = cam["w"] / 2.0, cam["h"] / 2.0
        dist = None
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, dist


class MultiViewCropDataset:
    """Unified dataset for Nerfstudio transforms.json and COLMAP multi-view crop scenes.

    Stores exact reversible metric normalization:
        xyz_norm = (xyz_world - scene_origin) / scene_scale
        xyz_world = xyz_norm * scene_scale + scene_origin
    so exported 3DGS point clouds / meshes always recover exact real-world meters/cm.
    """

    def __init__(
        self,
        scene_dir: str | Path,
        downscale: int = 1,
        eval_every: int = 8,
        undistort: bool = False,
        normalize_scene: bool = True,
        depth_dir: Optional[str | Path] = None,
        max_init_points: int = 200_000,
        init_ply: Optional[str | Path] = None,
        merge_init_ply: bool = False,
        mask_dir: Optional[str | Path] = None,
    ):
        self.scene_dir = Path(scene_dir)
        self.downscale = max(1, int(downscale))
        self.eval_every = int(eval_every)
        self.undistort = bool(undistort)
        self.depth_dir = Path(depth_dir) if depth_dir else None
        self.mask_dir = Path(mask_dir) if mask_dir else None

        transforms_json = self.scene_dir / "transforms.json"
        sparse_dir = self._find_colmap_sparse_dir()

        if transforms_json.exists():
            raw_frames, raw_xyz, raw_rgb = self._load_nerfstudio(transforms_json, sparse_dir)
        elif sparse_dir is not None:
            raw_frames, raw_xyz, raw_rgb = self._load_colmap(sparse_dir)
        else:
            raise FileNotFoundError(
                f"Scene {self.scene_dir} has neither transforms.json nor COLMAP sparse/0 directory."
            )

        if init_ply is not None and Path(init_ply).exists():
            ply_xyz, ply_rgb = load_ply_xyz_rgb(init_ply)
            if len(ply_xyz) > 0:
                if merge_init_ply and raw_xyz is not None and len(raw_xyz) > 0:
                    raw_xyz = np.concatenate([raw_xyz, ply_xyz], axis=0)
                    raw_rgb = np.concatenate([raw_rgb, ply_rgb], axis=0)
                else:
                    raw_xyz, raw_rgb = ply_xyz, ply_rgb

        # Compute reversible metric normalization from camera centers (or sparse points)
        cam_centers = np.stack([f["c2w"][:3, 3] for f in raw_frames], axis=0)
        if normalize_scene:
            self.scene_origin = cam_centers.mean(axis=0).astype(np.float64)
            radii = np.linalg.norm(cam_centers - self.scene_origin, axis=-1)
            self.scene_scale = float(max(np.percentile(radii, 90), 1e-3))
        else:
            self.scene_origin = np.zeros(3, dtype=np.float64)
            self.scene_scale = 1.0

        # Normalize cameras
        self.frames: List[CameraFrame] = []
        for rf in raw_frames:
            c2w = rf["c2w"].copy().astype(np.float64)
            c2w[:3, 3] = (c2w[:3, 3] - self.scene_origin) / self.scene_scale
            w2c = np.linalg.inv(c2w)
            self.frames.append(
                CameraFrame(
                    image_path=rf["image_path"],
                    width=rf["w"],
                    height=rf["h"],
                    K=rf["K"].astype(np.float32),
                    w2c=w2c.astype(np.float32),
                    c2w=c2w.astype(np.float32),
                    mask_path=rf.get("mask_path"),
                    depth_path=rf.get("depth_path"),
                    dist_coeffs=rf.get("dist_coeffs"),
                    name=rf["name"],
                )
            )

        # Normalize sparse init points (or synthesize bounded random cloud if missing)
        if raw_xyz is not None and len(raw_xyz) >= 64:
            xyz_norm = ((raw_xyz.astype(np.float64) - self.scene_origin) / self.scene_scale).astype(np.float32)
            rgb = raw_rgb.astype(np.float32)
            if len(xyz_norm) > max_init_points:
                rng = np.random.default_rng(42)
                idx = rng.choice(len(xyz_norm), size=max_init_points, replace=False)
                xyz_norm = xyz_norm[idx]
                rgb = rgb[idx]
        else:
            rng = np.random.default_rng(42)
            xyz_norm = rng.uniform(-0.8, 0.8, size=(20_000, 3)).astype(np.float32)
            rgb = rng.uniform(0.2, 0.8, size=(20_000, 3)).astype(np.float32)

        self.init_xyz = xyz_norm
        self.init_rgb = np.clip(rgb, 0.0, 1.0)
        self.scene_extent = float(
            np.linalg.norm(
                np.stack([f.c2w[:3, 3] for f in self.frames], axis=0), axis=-1
            ).max()
            * 1.1
        )

        # Train / test split (honor sparse/0/test.txt if present)
        test_list_path = (sparse_dir / "test.txt") if sparse_dir else None
        if test_list_path and test_list_path.exists():
            test_names = {l.strip() for l in test_list_path.read_text(encoding="utf-8").splitlines() if l.strip()}
            self.test_indices = [i for i, f in enumerate(self.frames) if Path(f.image_path).name in test_names]
            self.train_indices = [i for i in range(len(self.frames)) if i not in set(self.test_indices)]
        else:
            self.test_indices = [i for i in range(len(self.frames)) if self.eval_every > 0 and i % self.eval_every == 0]
            self.train_indices = [i for i in range(len(self.frames)) if i not in set(self.test_indices)]

        self._img_cache: Dict[int, Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = {}

    def _find_colmap_sparse_dir(self) -> Optional[Path]:
        for cand in [
            self.scene_dir / "sparse" / "0",
            self.scene_dir / "colmap" / "sparse" / "0",
            self.scene_dir / "sparse",
        ]:
            if (cand / "cameras.bin").exists() or (cand / "cameras.txt").exists():
                return cand
        return None

    def _resolve_downscaled_image(self, rel_path: str) -> Tuple[Path, float]:
        """Resolve image path; use pre-downscaled images_2/4/8 if present."""
        p = self.scene_dir / rel_path
        if self.downscale > 1:
            parts = Path(rel_path).parts
            if len(parts) >= 2 and parts[0] == "images":
                cand = self.scene_dir / f"images_{self.downscale}" / Path(*parts[1:])
                if cand.exists():
                    return cand, 1.0 / self.downscale
        return p, 1.0 / self.downscale

    def _find_optional_aux(self, img_path: Path, folder_names: List[str], explicit_dir: Optional[Path] = None) -> Optional[str]:
        stem = img_path.stem
        dirs = ([explicit_dir] if explicit_dir else []) + [self.scene_dir / d for d in folder_names]
        for d in dirs:
            if d is None or not d.exists():
                continue
            for suffix in ("", "_depth", "_mask"):
                for ext in [".png", ".npy", ".exr", ".tif", ".tiff", ".jpg", ".JPG"]:
                    cand = d / (stem + suffix + ext)
                    if cand.exists():
                        return str(cand)
        return None

    def _load_nerfstudio(self, transforms_json: Path, sparse_dir: Optional[Path]):
        meta = json.loads(transforms_json.read_text(encoding="utf-8"))
        w_orig = int(round(meta.get("w", 0)))
        h_orig = int(round(meta.get("h", 0)))
        fl_x = float(meta.get("fl_x", 0.0))
        fl_y = float(meta.get("fl_y", fl_x))
        cx = float(meta.get("cx", w_orig / 2.0))
        cy = float(meta.get("cy", h_orig / 2.0))
        dist = np.array(
            [
                float(meta.get("k1", 0.0)),
                float(meta.get("k2", 0.0)),
                float(meta.get("p1", 0.0)),
                float(meta.get("p2", 0.0)),
                float(meta.get("k3", 0.0)),
            ],
            dtype=np.float64,
        )
        has_dist = bool(np.any(np.abs(dist) > 1e-10))

        raw_frames = []
        for fr in meta["frames"]:
            img_path, scale_factor = self._resolve_downscaled_image(fr["file_path"])
            if not img_path.exists():
                continue
            fw = int(round(fr.get("w", w_orig)))
            fh = int(round(fr.get("h", h_orig)))
            if fw <= 0 or fh <= 0:
                with Image.open(img_path) as im:
                    fw, fh = im.size
            ffx = float(fr.get("fl_x", fl_x))
            ffy = float(fr.get("fl_y", fl_y))
            fcx = float(fr.get("cx", cx))
            fcy = float(fr.get("cy", cy))

            # Target dimensions after downscaling
            tw = max(1, int(round(fw * scale_factor)))
            th = max(1, int(round(fh * scale_factor)))
            sx = tw / float(fw)
            sy = th / float(fh)
            K = np.array([[ffx * sx, 0.0, fcx * sx], [0.0, ffy * sy, fcy * sy], [0.0, 0.0, 1.0]], dtype=np.float64)

            # Nerfstudio transforms.json uses OpenGL c2w (+X right, +Y up, -Z forward).
            # Convert to OpenCV c2w (+X right, +Y down, +Z forward) for gsplat.
            c2w = np.asarray(fr["transform_matrix"], dtype=np.float64)
            c2w = c2w.copy()
            c2w[:3, 1:3] *= -1.0

            mask_path = None
            if "mask_path" in fr and (self.scene_dir / fr["mask_path"]).exists():
                mask_path = str(self.scene_dir / fr["mask_path"])
            else:
                mask_path = self._find_optional_aux(img_path, ["masks", "mask"], explicit_dir=self.mask_dir)

            depth_path = None
            if "depth_file_path" in fr and (self.scene_dir / fr["depth_file_path"]).exists():
                depth_path = str(self.scene_dir / fr["depth_file_path"])
            else:
                depth_path = self._find_optional_aux(img_path, ["depth", "depths"], explicit_dir=self.depth_dir)

            raw_frames.append(
                {
                    "image_path": str(img_path),
                    "w": tw,
                    "h": th,
                    "K": K,
                    "c2w": c2w,
                    "mask_path": mask_path,
                    "depth_path": depth_path,
                    "dist_coeffs": dist if has_dist else None,
                    "name": Path(fr["file_path"]).name,
                }
            )

        raw_frames.sort(key=lambda x: x["name"])

        # Load sparse point cloud (prefer sparse_pc.ply, then COLMAP points3D)
        raw_xyz, raw_rgb = None, None
        ply_cand = self.scene_dir / "sparse_pc.ply"
        if ply_cand.exists():
            raw_xyz, raw_rgb = load_ply_xyz_rgb(ply_cand)
        elif sparse_dir is not None:
            try:
                raw_xyz, raw_rgb = load_colmap_points3d(sparse_dir)
                applied_transform = meta.get("applied_transform", None)
                if applied_transform is not None and len(raw_xyz) > 0:
                    t_mat = np.asarray(applied_transform, dtype=np.float64)
                    raw_xyz = (raw_xyz.astype(np.float64) @ t_mat[:3, :3].T + t_mat[:3, 3]).astype(np.float32)
            except FileNotFoundError:
                pass
        return raw_frames, raw_xyz, raw_rgb

    def _load_colmap(self, sparse_dir: Path):
        cams = _read_colmap_cameras(sparse_dir)
        imgs = _read_colmap_images(sparse_dir)

        img_root = None
        for cand in ["images", "color", "rgb"]:
            if (self.scene_dir / cand).exists():
                img_root = self.scene_dir / cand
                break
        if img_root is None:
            raise FileNotFoundError(f"Could not find images/ or color/ directory under {self.scene_dir}")

        raw_frames = []
        for im in imgs:
            img_path = img_root / im["name"]
            if not img_path.exists():
                img_path = img_root / Path(im["name"]).name
            if not img_path.exists():
                continue
            cam = cams[im["cam_id"]]
            K, dist = _camera_to_K_and_dist(cam)
            tw = max(1, int(round(cam["w"] / self.downscale)))
            th = max(1, int(round(cam["h"] / self.downscale)))
            sx = tw / float(cam["w"])
            sy = th / float(cam["h"])
            K_scaled = K.copy()
            K_scaled[0, :] *= sx
            K_scaled[1, :] *= sy

            R = _qvec2rotmat(im["qvec"])
            t = im["tvec"]
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3] = R
            w2c[:3, 3] = t
            c2w = np.linalg.inv(w2c)

            mask_path = self._find_optional_aux(img_path, ["masks", "mask"], explicit_dir=self.mask_dir)
            depth_path = self._find_optional_aux(img_path, ["depth", "depths"], explicit_dir=self.depth_dir)

            raw_frames.append(
                {
                    "image_path": str(img_path),
                    "w": tw,
                    "h": th,
                    "K": K_scaled,
                    "c2w": c2w,
                    "mask_path": mask_path,
                    "depth_path": depth_path,
                    "dist_coeffs": dist,
                    "name": Path(im["name"]).name,
                }
            )

        raw_xyz, raw_rgb = load_colmap_points3d(sparse_dir)
        return raw_frames, raw_xyz, raw_rgb

    def denormalize_points(self, xyz_norm: np.ndarray) -> np.ndarray:
        """Transform normalized scene XYZ back to original metric world coordinates."""
        return (xyz_norm.astype(np.float64) * self.scene_scale + self.scene_origin).astype(np.float32)

    def load_frame_tensors(
        self, idx: int, cache: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Load RGB (H,W,3) float32 [0,1], optional mask (H,W) float32 [0,1], optional depth (H,W) float32."""
        if cache and idx in self._img_cache:
            return self._img_cache[idx]

        fr = self.frames[idx]
        with Image.open(fr.image_path) as im:
            im = im.convert("RGB")
            if im.size != (fr.width, fr.height):
                im = im.resize((fr.width, fr.height), Image.Resampling.LANCZOS)
            rgb = np.asarray(im, dtype=np.float32) / 255.0

        if self.undistort and fr.dist_coeffs is not None and cv2 is not None:
            rgb = cv2.undistort(rgb, fr.K.astype(np.float64), fr.dist_coeffs)
            rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)

        mask = None
        if fr.mask_path and os.path.exists(fr.mask_path):
            with Image.open(fr.mask_path) as mk:
                mk = mk.convert("L")
                if mk.size != (fr.width, fr.height):
                    mk = mk.resize((fr.width, fr.height), Image.Resampling.NEAREST)
                mask = (np.asarray(mk, dtype=np.float32) > 127.0).astype(np.float32)

        depth = None
        if fr.depth_path and os.path.exists(fr.depth_path):
            if fr.depth_path.endswith(".npy"):
                d = np.load(fr.depth_path).astype(np.float32)
            else:
                with Image.open(fr.depth_path) as dp:
                    d = np.asarray(dp, dtype=np.float32)
            d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            if d.size > 0 and d.max() > 100.0:
                d = d / 1000.0  # mm -> meters
            if d.shape[:2] != (fr.height, fr.width) and cv2 is not None:
                d = cv2.resize(d, (fr.width, fr.height), interpolation=cv2.INTER_NEAREST)
            # Convert metric depth to normalized scene units
            depth = (d / float(self.scene_scale)).astype(np.float32)

        if cache:
            self._img_cache[idx] = (rgb, mask, depth)
        return rgb, mask, depth
