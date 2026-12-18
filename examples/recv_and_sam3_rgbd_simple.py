#!/usr/bin/env python3
import argparse
import time
import sys
import os
import cv2
import numpy as np

import rerun as rr
import rerun.blueprint as rrb

# Ensure the root directory is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared_rgbd import visualize_rgbd
from shared_robot_io import SensorClient, add_sensor_args, log_joint_states, stream_rgbd
from stretch4_human_pose_estimation.sam3_body_segmentation import SAM3Pipeline, ContinuousSAM3VideoPipeline

COLORS = [
    [255, 0, 0],   # Red
    [0, 255, 0],   # Green
    [0, 0, 255],   # Blue
    [255, 255, 0], # Yellow
    [0, 255, 255], # Cyan
    [255, 0, 255], # Magenta
    [255, 128, 0], # Orange
    [128, 0, 255], # Purple
]

def main():
    parser = argparse.ArgumentParser(description="Segment the robot's RGB-D stream with SAM 3.1.")
    add_sensor_args(parser)
    parser.add_argument('--disable-rate-print', action='store_true', help='Disable printing of the receiving rate.')
    parser.add_argument('--prompt', type=str, default='people', help="Text prompt for SAM 3.1 segmentation (default: people)")
    parser.add_argument('--tracking', action='store_true', help='Use SAM 3.1 continuous video tracking instead of per-frame segmentation.')
    args = parser.parse_args()
    
    print(f"Initializing SAM 3.1 Pipeline (Prompt: {args.prompt}, Tracking: {args.tracking})...")
    try:
        if args.tracking:
            pipeline = ContinuousSAM3VideoPipeline(prompt=args.prompt)
            inference_states = {}
            frames_received_per_cam = {}
        else:
            pipeline = SAM3Pipeline(prompt=args.prompt)
            inference_states = None
    except Exception as e:
        print(f"Error initializing SAM 3.1 pipeline: {e}")
        return
        
    sensors = SensorClient(ip_address=args.robot_ip)
    
    print("Initializing ReRun...")
    rr.init("Stretch SAM 3.1 Emulated RGBD Live", spawn=False)
    rr.spawn(memory_limit="6GB")

    camera_views = [
        rrb.Spatial2DView(name="Left Camera", origin="Cameras/left"),
        rrb.Spatial2DView(name="Right Camera", origin="Cameras/right"),
        rrb.Spatial2DView(name="Center Camera", origin="Cameras/center")
    ]
    
    timeseries_views = [
        rrb.TimeSeriesView(name="Lift & Arm", origin="Telemetry/LiftArm"),
        rrb.TimeSeriesView(name="Wrist", origin="Telemetry/Wrist"),
    ]

    view_layout = rrb.Horizontal(
        rrb.Vertical(
            rrb.Spatial3DView(name="Base Frame", origin="/", contents=["+ Pointclouds/base_frame/**"]),
            rrb.Spatial3DView(name="Segmented People", origin="/", contents=["+ SegmentedPeople/**"])
        ),
        rrb.Vertical(
            rrb.Horizontal(*camera_views),
            rrb.Horizontal(*timeseries_views)
        ),
        column_shares=[2, 3]
    )

    blueprint = rrb.Blueprint(
        view_layout,
        rrb.BlueprintPanel(expanded=False),
        rrb.TimePanel(),
    )
    rr.send_blueprint(blueprint)

    PREV_NUM_PEOPLE_CACHE = {}

    print("Receiving stream... Press 'Ctrl+C' to exit.")
    
    last_print_time = time.time()
    frames_received = 0
    
    try:
        for frames, joint_states in stream_rgbd(sensors, args.camera):
            frames_received += 1
            log_joint_states(joint_states)

            for frame in frames:
                c_name = frame.camera
                
                # --- SAM 3.1 Segmentation ---
                image_bgr = frame.image.copy()
                orig_h, orig_w = image_bgr.shape[:2]
                
                if args.tracking:
                    if c_name not in inference_states:
                        inference_states[c_name] = pipeline.init_state()
                        frames_received_per_cam[c_name] = 0
                        
                    frame_idx = frames_received_per_cam[c_name]
                    inf_state = inference_states[c_name]
                    
                    pipeline.add_frame_to_state(inf_state, frame_idx, image_bgr)
                    if frame_idx == 0:
                        pipeline.add_text_prompt(inf_state, frame_idx, obj_id=1, text=args.prompt)
                    results = pipeline.track_step(inf_state, frame_idx)
                    
                    frames_received_per_cam[c_name] += 1
                else:
                    results = pipeline.predict(image_bgr)
                
                # Clears old rerun annotations
                prev_num = PREV_NUM_PEOPLE_CACHE.get(c_name, 0)
                curr_num = len(results)
                for i in range(curr_num, prev_num):
                    rr.log(f"SegmentedPeople/{c_name}/person_{i}_pts", rr.Clear(recursive=True))
                    rr.log(f"SegmentedPeople/{c_name}/person_{i}_center", rr.Clear(recursive=True))
                    rr.log(f"Pointclouds/base_frame/{c_name}/person_{i}_center", rr.Clear(recursive=True))
                    rr.log(f"Cameras/{c_name}/skeletal_overlay/person_{i}", rr.Clear(recursive=True))
                PREV_NUM_PEOPLE_CACHE[c_name] = curr_num
    
                visualize_rgbd(frame)
    
                for i, res in enumerate(results):
                    color = COLORS[i % len(COLORS)]
                    
                    rr.log(f"SegmentedPeople/{c_name}/person_{i}_center", rr.Clear(recursive=True))
                    rr.log(f"Pointclouds/base_frame/{c_name}/person_{i}_center", rr.Clear(recursive=True))
                    
                    # 1. Visualize 2D boxes
                    box = res.get("box", None)
                    if box is not None:
                        xmin, ymin, xmax, ymax = box[:4]
                        center = [(xmin + xmax) / 2, (ymin + ymax) / 2]
                        half_sizes = [(xmax - xmin) / 2, (ymax - ymin) / 2]
                        rr.log(f"Cameras/{c_name}/skeletal_overlay/person_{i}/bbox", rr.Boxes2D(centers=[center], half_sizes=[half_sizes], colors=[color]))
                            
                    mask = np.array(res.get("mask", []))
                    if len(mask) > 0:
                        outline = np.array(mask, np.float32).reshape((-1, 2))
                        rr.log(f"Cameras/{c_name}/skeletal_overlay/person_{i}/mask", rr.LineStrips2D([outline], colors=[color]))
                        
                        # 2. Extract 3D Segmented Points
                        binary_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
                        cv2.fillPoly(binary_mask, [outline.astype(np.int32).reshape(-1, 1, 2)], 1)
                        pts_3d_base = frame.points_in_mask(binary_mask)
                        if len(pts_3d_base) > 0:
                            # Compute median before subsampling
                            median_pt = np.median(pts_3d_base, axis=0)
                            
                            # Subsample if too many points to avoid slowing down rerun
                            if len(pts_3d_base) > 5000:
                                indices = np.random.choice(len(pts_3d_base), 5000, replace=False)
                                pts_3d_base = pts_3d_base[indices]
                                
                            rr.log(f"SegmentedPeople/{c_name}/person_{i}_pts", 
                                   rr.Points3D(pts_3d_base, colors=[color], radii=[0.005]))
                                   
                            sphere_radius = 0.05
                            rr.log(f"SegmentedPeople/{c_name}/person_{i}_center", 
                                   rr.Points3D([median_pt], colors=[color], radii=[sphere_radius]))
                            rr.log(f"Pointclouds/base_frame/{c_name}/person_{i}_center", 
                                   rr.Points3D([median_pt], colors=[color], radii=[sphere_radius]))
                        else:
                            rr.log(f"SegmentedPeople/{c_name}/person_{i}_pts", rr.Clear(recursive=True))
                            rr.log(f"SegmentedPeople/{c_name}/person_{i}_center", rr.Clear(recursive=True))
                            rr.log(f"Pointclouds/base_frame/{c_name}/person_{i}_center", rr.Clear(recursive=True))
        
            # Print stats
            current_time = time.time()
            elapsed = current_time - last_print_time
            if elapsed >= 1.0:
                if not args.disable_rate_print:
                    hz = frames_received / elapsed
                    print(f"Rate: {hz:.2f} Hz")
                frames_received = 0
                last_print_time = current_time
                
    except KeyboardInterrupt:
        pass
    finally:
        sensors.stop()
        print("\nStopped receiving.")

if __name__ == "__main__":
    main()
