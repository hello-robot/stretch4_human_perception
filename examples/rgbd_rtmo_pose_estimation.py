#!/usr/bin/env python3
"""
Minimized RGB-D RTMO pose estimation script.

This script performs a minimal loop:
1. Receives an upright RGB-D image
2. Uses RTMO to detect humans and estimate pose skeletons in the image
3. Creates a dense depth version of the sparse depth image
4. Visualizes the RTMO results overlaid on the RGB-D image
5. Creates a 3D version of the RTMO pose skeleton by looking up dense depth at keypoints
6. Visualizes the 3D RTMO results in the RGB-D point cloud
"""

import argparse
import os
import rerun as rr
import rerun.blueprint as rrb

from stretch4_body.core.hello_utils import LoopTimer
from stretch4_human_pose_estimation import (
    RTMOPipeline,
    CVPR_KEYPOINT_COLORS_RGB,
    CVPR_EDGE_COLORS_RGB
)
from shared_rgbd import UprightRGBD
from shared_robot_io import SensorClient, add_sensor_args, stream_rgbd

# Definition of the skeletal edges according to COCO 17-keypoint format used by RTMO
RTMO_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 11), (6, 12)
]

def process_and_visualize(frame: UprightRGBD, pipeline: RTMOPipeline, kpt_thr: float = 0.3):
    """
    Main loop iteration processing one RGB-D image.
    """
    c_name = frame.camera
    rr.set_time("timestamp", timestamp=frame.timestamp)
    
    # Use RTMO to detect humans and estimate their pose skeletons in the RGB image
    results = pipeline.predict(frame.image)
    
    # Create a dense depth version of the sparse depth image component of the RGB-D image
    dense_depth = frame.dense_depth()
    height, width = dense_depth.shape

    # Visualize the RTMO results on an RGB-D image visualization
    rr.log(f"Cameras/{c_name}/rgb", rr.Image(frame.image, color_model="BGR").compress())
    rr.log(f"Cameras/{c_name}/dense_depth", rr.DepthImage(dense_depth, meter=1.0))
    rr.log(f"Cameras/{c_name}/sparse_depth", rr.DepthImage(frame.depth_image, meter=1.0))

    # Clear previously logged skeletons to avoid ghosting (we clear the whole parent entity)
    rr.log(f"Cameras/{c_name}/skeletal_overlay", rr.Clear(recursive=True))
    rr.log(f"Pointclouds/base_frame/{c_name}/Skeletons", rr.Clear(recursive=True))

    rr.log(
        f"Pointclouds/base_frame/{c_name}",
        rr.Points3D(frame.pointcloud, colors=frame.pointcloud_colors, radii=[0.0025]),
    )

    for i, res in enumerate(results):
        kpts_2d = res["keypoints"]
        
        valid_kpts_2d = []
        valid_colors_2d = []
        valid_3d_indices = []
        valid_u = []
        valid_v = []
        valid_z = []
        
        # Create a 3D version of the RTMO pose skeleton by using the dense depth
        for k, (u, v, conf) in enumerate(kpts_2d):
            if conf > kpt_thr:
                valid_kpts_2d.append([u, v])
                
                u_int, v_int = int(round(u)), int(round(v))
                if 0 <= u_int < width and 0 <= v_int < height and dense_depth[v_int, u_int] > 0:
                    valid_3d_indices.append(k)
                    valid_u.append(u)
                    valid_v.append(v)
                    valid_z.append(dense_depth[v_int, u_int])
                        
                # 2D Colors
                if k < len(CVPR_KEYPOINT_COLORS_RGB):
                    valid_colors_2d.append(CVPR_KEYPOINT_COLORS_RGB[k])
                else:
                    valid_colors_2d.append([0, 255, 0])
                        
        # Visualize the 2D keypoints and skeleton lines
        if valid_kpts_2d:
            rr.log(f"Cameras/{c_name}/skeletal_overlay/person_{i}/keypoints", rr.Points2D(valid_kpts_2d, colors=valid_colors_2d, radii=3.0))
            
        lines_2d = []
        lines_2d_colors = []
        for edge_idx, (p1, p2) in enumerate(RTMO_EDGES):
            if p1 < len(kpts_2d) and p2 < len(kpts_2d):
                if kpts_2d[p1][2] > kpt_thr and kpts_2d[p2][2] > kpt_thr:
                    lines_2d.append([kpts_2d[p1][:2], kpts_2d[p2][:2]])
                    if edge_idx < len(CVPR_EDGE_COLORS_RGB):
                        lines_2d_colors.append(CVPR_EDGE_COLORS_RGB[edge_idx])
                    else:
                        lines_2d_colors.append([0, 255, 0])
        if lines_2d:
            rr.log(f"Cameras/{c_name}/skeletal_overlay/person_{i}/skeleton", rr.LineStrips2D(lines_2d, colors=lines_2d_colors))
            
        # Create and visualize the 3D skeleton points and lines
        kpts_3d_base_dict = {}
        if valid_3d_indices:
            pts_base_list = []
            pts_base_colors = []
            for idx, p_base in zip(valid_3d_indices, frame.unproject(valid_u, valid_v, valid_z)):
                kpts_3d_base_dict[idx] = p_base
                pts_base_list.append(p_base)
                if idx < len(CVPR_KEYPOINT_COLORS_RGB):
                    pts_base_colors.append(CVPR_KEYPOINT_COLORS_RGB[idx])
                else:
                    pts_base_colors.append([0, 255, 0])
                
            # If a 3D keypoint is undefined, it is not in pts_base_list and won't be displayed
            if pts_base_list:
                rr.log(f"Pointclouds/base_frame/{c_name}/Skeletons/person_{i}_pts", 
                       rr.Points3D(pts_base_list, colors=pts_base_colors, radii=[0.015]))
                       
            lines_base = []
            lines_base_colors = []
            for edge_idx, (p1, p2) in enumerate(RTMO_EDGES):
                if p1 in kpts_3d_base_dict and p2 in kpts_3d_base_dict:
                    lines_base.append([kpts_3d_base_dict[p1], kpts_3d_base_dict[p2]])
                    if edge_idx < len(CVPR_EDGE_COLORS_RGB):
                        lines_base_colors.append(CVPR_EDGE_COLORS_RGB[edge_idx])
                    else:
                        lines_base_colors.append([0, 255, 0])
                        
            if lines_base:
                rr.log(f"Pointclouds/base_frame/{c_name}/Skeletons/person_{i}", 
                       rr.LineStrips3D(lines_base, colors=lines_base_colors, radii=[0.005]))

def _parse_args():
    parser = argparse.ArgumentParser(description="Minimized version of RTMO pose estimation with RGBD streams.")
    add_sensor_args(parser)
    parser.add_argument("--show_fps", action="store_true", help="Show the FPS of the stream.")
    parser.add_argument("--size", type=str, choices=['t', 's', 'm', 'l'], default='m', help="Size of the RTMO model to run (default: m)")
    parser.add_argument("--device", type=str, choices=["AUTO", "CPU", "NPU", "GPU"], default="AUTO", help="Inference device (default: AUTO)")

    return parser.parse_args()

def main():
    args = _parse_args()
    
    # Initialize RTMO pipeline
    print(f"Initializing RTMO Pipeline (Size: {args.size}, Device: {args.device})...")
    try:
        pipeline = RTMOPipeline(size=args.size, device=args.device)
    except Exception as e:
        print(f"Error initializing RTMO pipeline: {e}")
        return

    # Initialize Rerun
    print("Initializing RGBD Streamer with Lidars...")
    rr.init("Stretch RGBD RTMO Minimal", spawn=False)
    rr.spawn(memory_limit="6GB")

    # Load the blueprint
    blueprint_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "new_rgbd_rtmo_pose_estimation.rbl")
    if os.path.exists(blueprint_path):
        print(f"Loading ReRun blueprint from {blueprint_path}")
        rr.log_file_from_path(blueprint_path)
    else:
        print("Blueprint file not found. Falling back to default layout.")
        blueprint = rrb.Blueprint(
            rrb.Vertical(
                rrb.Spatial3DView(name="Base Frame", origin="/", contents=["+ Pointclouds/base_frame/**"]),
                rrb.Horizontal(
                    rrb.Spatial2DView(name="Left Camera", origin="Cameras/left"),
                    rrb.Spatial2DView(name="Center Camera", origin="Cameras/center"),
                    rrb.Spatial2DView(name="Right Camera", origin="Cameras/right"),
                ),
                row_shares=[3, 1]
            ),
            rrb.BlueprintPanel(),
        )
        rr.send_blueprint(blueprint)

    print("Streaming started. Ctrl+C to exit.")

    loop_timer = LoopTimer()
    loop_timer.start_of_iteration()
    
    sensors = SensorClient(ip_address=args.robot_ip)
    try:
        # Main processing loop
        for frames, _ in stream_rgbd(sensors, args.camera):
            if args.show_fps:
                loop_timer.end_of_iteration()
                loop_timer.pretty_print(minimum=True)
                loop_timer.start_of_iteration()

            for frame in frames:
                process_and_visualize(frame, pipeline)

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        sensors.stop()

if __name__ == "__main__":
    main()
