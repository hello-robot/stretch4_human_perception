"""An upright RGB-D image from a head camera, and tools to work with it. Shared by the examples."""
import functools
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rerun as rr

# np.rot90 turns that make each camera's image upright.
UPRIGHT_TURNS = {"left": 1, "right": -1, "center": -1}

# Dense depth only fills pixels this close to a lidar point, as a fraction of the image height.
MAX_INTERPOLATION_DISTANCE = 75 / 1280

RERUN_MAX_DEPTH_M = 10.0


@dataclass
class UprightRGBD:
    """An RGB-D frame with the image, depth and masks all upright and aligned with each other.

    3D points are relative to the robot's `base_link`, like the forward kinematics of urdfs/calder_ik.urdf.
    """

    camera: str  # "left", "right" or "center"
    timestamp: float
    image: np.ndarray  # BGR
    depth_image: np.ndarray  # Sparse depth from the lidar in meters, 0 where there is none
    pointcloud: np.ndarray  # (N, 3)
    pointcloud_colors: np.ndarray  # (N, 3) RGB
    vignette_mask: np.ndarray | None  # True where the lens lets light through, if known
    depth_mask: np.ndarray | None  # True where the lidar can see, if known
    focal_length: float  # pixels
    _camera_matrix: np.ndarray  # These describe the image before it was turned upright.
    _distortion_coefficients: np.ndarray
    _is_fisheye: bool
    _T_base_to_cam: np.ndarray

    @classmethod
    def from_sensor_frame(cls, sensor_frame) -> "UprightRGBD":
        """Takes a frame from one of SensorClient's rgbd_left(), rgbd_right() or rgbd_center() streams."""
        rgbd = sensor_frame.data
        camera = rgbd.camera.removeprefix("head_")
        turns = UPRIGHT_TURNS[camera]
        image = np.ascontiguousarray(np.rot90(rgbd.image_frame.image_raw, turns))
        vignette_mask, depth_mask = load_masks(sensor_frame.robot_id, camera, rgbd.lidars, image.shape[:2])

        T_footprint_to_base_link = np.linalg.inv(rgbd.T_base_link_to_footprint)
        return cls(
            camera=camera,
            timestamp=rgbd.timestamp,
            image=image,
            depth_image=np.ascontiguousarray(np.rot90(rgbd.depth_image, turns)),
            pointcloud=_transform(rgbd.pointcloud_base, T_footprint_to_base_link),
            pointcloud_colors=rgbd.pointcloud_colors,
            vignette_mask=vignette_mask,
            depth_mask=depth_mask,
            focal_length=float(rgbd.camera_matrix[0, 0]),
            _camera_matrix=rgbd.camera_matrix,
            _distortion_coefficients=rgbd.distortion_coefficients,
            _is_fisheye=rgbd.is_fisheye,
            _T_base_to_cam=rgbd.T_base_to_cam @ rgbd.T_base_link_to_footprint,
        )

    def unproject(self, u, v, z) -> np.ndarray:
        """The (N, 3) points in the base frame at pixels (u, v) of the upright image, at depths z in meters."""
        if len(u) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        pixels = self._to_sensor_pixels(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)).reshape(-1, 1, 2)
        if self._is_fisheye:
            rays = cv2.fisheye.undistortPoints(pixels, self._camera_matrix, self._distortion_coefficients)
        else:
            # The default of 5 iterations is too few near the edges of a wide-angle lens.
            rays = cv2.undistortPointsIter(pixels, self._camera_matrix, self._distortion_coefficients, None, None,
                                           (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-9))
        rays = rays.reshape(-1, 2)
        z = np.asarray(z, dtype=np.float64)
        points_cam = np.column_stack([rays[:, 0] * z, rays[:, 1] * z, z])
        return _transform(points_cam, np.linalg.inv(self._T_base_to_cam))

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where (N, 3) points in the base frame are in the upright image, as (N, 2) pixels and (N,) depths.

        Points behind the camera have a negative depth, and their pixels mean nothing.
        """
        points_cam = _transform(np.asarray(points, dtype=np.float64), self._T_base_to_cam)
        depths = points_cam[:, 2].copy()
        points_cam[depths <= 0, 2] = 0.01
        project = cv2.fisheye.projectPoints if self._is_fisheye else cv2.projectPoints
        pixels, _ = project(points_cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                            self._camera_matrix, self._distortion_coefficients)
        u, v = pixels.reshape(-1, 2).T
        height, width = self.image.shape[:2]
        if UPRIGHT_TURNS[self.camera] == 1:
            return np.column_stack([v, height - 1 - u]), depths
        return np.column_stack([width - 1 - v, u]), depths

    def _to_sensor_pixels(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Undoes the turn that made the image upright."""
        height, width = self.image.shape[:2]
        if UPRIGHT_TURNS[self.camera] == 1:
            return np.column_stack([height - 1 - v, u])
        return np.column_stack([v, width - 1 - u])

    def points_in_mask(self, mask: np.ndarray) -> np.ndarray:
        """The lidar points in the base frame that `mask` covers, without any where the lidar cannot really see."""
        mask = mask > 0
        if self.depth_mask is not None:
            mask &= self.depth_mask
        # The point cloud has one point per pixel with depth, in the pixel order of the image before it was turned.
        turns = UPRIGHT_TURNS[self.camera]
        return self.pointcloud[np.rot90(mask, -turns)[np.rot90(self.depth_image, -turns) > 0]]

    def dense_depth(self) -> np.ndarray:
        """The depth image with the gaps between lidar points filled in from the nearest one."""
        has_depth = self.depth_image > 0
        if not has_depth.any():
            return np.zeros_like(self.depth_image)
        distances, labels = cv2.distanceTransformWithLabels(
            np.where(has_depth, 0, 255).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE, labelType=cv2.DIST_LABEL_PIXEL)
        depth_of_label = np.zeros(labels.max() + 1, dtype=np.float32)
        depth_of_label[labels[has_depth]] = self.depth_image[has_depth]
        dense = depth_of_label[labels]
        dense[distances > MAX_INTERPOLATION_DISTANCE * dense.shape[0]] = 0.0
        for mask in (self.vignette_mask, self.depth_mask):
            if mask is not None:
                dense[~mask] = 0.0
        return dense


def _transform(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.copy()
    return cv2.transform(points.reshape(-1, 1, 3), T[:3]).reshape(-1, 3)


@functools.lru_cache
def load_masks(robot_id: str, camera: str, lidars: tuple[str, ...], shape: tuple[int, int]):
    """The robot's (vignette mask, depth mask) for an upright image of `shape`. None for a mask that was never made.

    They are optional calibration files, in ~/stretch_user/<robot_id>/calibration_cameras on this computer.
    """
    fleet_path = os.environ.get("HELLO_FLEET_PATH", os.path.expanduser("~/stretch_user"))
    directory = Path(fleet_path) / (robot_id or "") / "calibration_cameras"
    lidar = "both" if len(lidars) == 2 else lidars[0]

    def load(file_name):
        path = directory / file_name
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
        if mask is None:
            print(f"Note: continuing without the optional mask {path}.")
            return None
        if mask.shape[0] < mask.shape[1]:
            mask = np.rot90(mask, UPRIGHT_TURNS[camera])
        return cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0

    return load(f"rgb_vignette_mask_{camera}_camera.png"), load(f"depth_valid_mask_{camera}_camera_{lidar}_lidar.png")


def visualize_rgbd(frame: UprightRGBD):
    """Logs the image, depth and points to Rerun."""
    rr.set_time("timestamp", timestamp=frame.timestamp)
    image = frame.image
    if frame.vignette_mask is not None:
        image = image.copy()
        image[~frame.vignette_mask] = 0
    depth_range = [0.0, RERUN_MAX_DEPTH_M]
    rr.log(f"Cameras/{frame.camera}/dense_depth", rr.DepthImage(frame.dense_depth(), meter=1.0, depth_range=depth_range))
    rr.log(f"Cameras/{frame.camera}/depth", rr.DepthImage(frame.depth_image, meter=1.0, depth_range=depth_range))
    rr.log(f"Cameras/{frame.camera}/rgb", rr.Image(image, color_model="BGR").compress())
    rr.log(f"Pointclouds/base_frame/{frame.camera}",
           rr.Points3D(frame.pointcloud, colors=frame.pointcloud_colors, radii=[0.01]))
