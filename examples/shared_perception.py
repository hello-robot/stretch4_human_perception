import cv2
import numpy as np
import rerun as rr

import fist_bump_demo_config as config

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

class SegmentedObjectTracker:
    def __init__(self, pipeline, prompt):
        self.pipeline = pipeline
        self.prompt = prompt
        self.inference_states = {}
        self.frames_received_per_cam = {}
        self.prev_num_people_cache = {}

    def process_frame(self, frame, max_pts_to_disp=5000):
        """Segments an UprightRGBD and finds where each object is in 3D."""
        c_name = frame.camera
        
        image_bgr = frame.image.copy()
        orig_h, orig_w = image_bgr.shape[:2]
            
        if c_name not in self.inference_states:
            self.inference_states[c_name] = self.pipeline.init_state()
            self.frames_received_per_cam[c_name] = 0
            
        frame_idx = self.frames_received_per_cam[c_name]
        inf_state = self.inference_states[c_name]
        
        self.pipeline.add_frame_to_state(inf_state, frame_idx, image_bgr)
        if frame_idx == 0:
            self.pipeline.add_text_prompt(inf_state, frame_idx, obj_id=1, text=self.prompt)
        results = self.pipeline.track_step(inf_state, frame_idx)
        
        self.frames_received_per_cam[c_name] += 1
        
        # Clears old rerun annotations
        prev_num = self.prev_num_people_cache.get(c_name, 0)
        curr_num = len(results)
        for i in range(curr_num, prev_num):
            rr.log(f"SegmentedPeople/{c_name}/person_{i}_pts", rr.Clear(recursive=True))
            rr.log(f"SegmentedPeople/{c_name}/person_{i}_center", rr.Clear(recursive=True))
            rr.log(f"Pointclouds/base_frame/{c_name}/person_{i}_center", rr.Clear(recursive=True))
            rr.log(f"Cameras/{c_name}/skeletal_overlay/person_{i}", rr.Clear(recursive=True))
        self.prev_num_people_cache[c_name] = curr_num

        objects_3d_info = {}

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
                    # Median of all points
                    median_3d = np.median(pts_3d_base, axis=0)
                    
                    # Project back to image
                    u_proj = frame.project(median_3d[None])[0][0, 0]
                    
                    # Planar distance calculation
                    planar_dists = np.sqrt(pts_3d_base[:, 0]**2 + pts_3d_base[:, 1]**2)
                    
                    num_pts = len(planar_dists)
                    num_closest = max(1, int(0.05 * num_pts))
                    sorted_dists = np.sort(planar_dists)
                    closest_5pct_dists = sorted_dists[:num_closest]
                    closest_median_dist = np.median(closest_5pct_dists)
                    
                    objects_3d_info[i] = {
                        'median_3d': median_3d,
                        'closest_median_dist': closest_median_dist,
                        'u_proj': u_proj
                    }
                    
                    if len(pts_3d_base) > max_pts_to_disp:
                        indices = np.random.choice(len(pts_3d_base), max_pts_to_disp, replace=False)
                        disp_pts = pts_3d_base[indices]
                    else:
                        disp_pts = pts_3d_base
                        
                    rr.log(f"SegmentedPeople/{c_name}/person_{i}_pts", 
                            rr.Points3D(disp_pts, colors=[color], radii=[0.005]))
                            
                    sphere_radius = config.SEGMENTED_REGION_SPHERE_RADIUS_M
                    rr.log(f"SegmentedPeople/{c_name}/person_{i}_center", 
                            rr.Points3D([median_3d], colors=[color], radii=[sphere_radius]))
                    rr.log(f"Pointclouds/base_frame/{c_name}/person_{i}_center", 
                            rr.Points3D([median_3d], colors=[color], radii=[sphere_radius]))
                else:
                    rr.log(f"SegmentedPeople/{c_name}/person_{i}_pts", rr.Clear(recursive=True))
                    rr.log(f"SegmentedPeople/{c_name}/person_{i}_center", rr.Clear(recursive=True))
                    rr.log(f"Pointclouds/base_frame/{c_name}/person_{i}_center", rr.Clear(recursive=True))
                    
        return objects_3d_info, orig_w, orig_h

