#!/usr/bin/env python3
import argparse
import time
import sys
import os
import numpy as np
from enum import Enum

import rerun as rr
import rerun.blueprint as rrb

# Ensure the root directory is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stretch4_human_pose_estimation.sam3_body_segmentation import ContinuousSAM3VideoPipeline

import follow_person_demo_config as config

from shared_perception import SegmentedObjectTracker
from shared_rgbd import visualize_rgbd
from shared_robot_control import (
    BaseSpeed,
    add_speed_arg,
    connect_to_robot,
    disconnect_from_robot,
    get_base_speed,
)
from shared_robot_io import (
    SensorError,
    add_sensor_args,
    log_joint_states,
    stream_rgbd,
)

class State(Enum):
    INITIALIZE = 0
    FIND_PERSON = 1
    FOLLOW_PERSON = 2
    STOPPED = 3

class FollowPersonFSM:
    """
    State machine that picks the closest person and drives the base to follow them.

    Attributes:
        state: The current state of the follower.
        robot: The RobotClient that the base commands go to.
        base_speed: The base's velocity and acceleration limits that a command of 1.0 maps to.
        target_person_id: The key of the followed person in the people info, or None.
        last_target_pos: The followed person's last 3D position in the base frame, or None.
    """

    def __init__(self, robot, base_speed: BaseSpeed):
        """
        Initialize the follower in the INITIALIZE state.

        Args:
            robot: A started RobotClient.
            base_speed: The base's velocity and acceleration limits that a command of 1.0 maps to.
        """
        self.state = State.INITIALIZE
        self.robot = robot
        self.base_speed = base_speed
        self.target_person_id = None
        self.last_target_pos = None

    def stop(self):
        self.robot.base.set_velocity(0, 0, 0)

    def update(self, people_3d_info: dict[str, dict], orig_w: int | None = None) -> str | None:
        """
        Advance the state machine with the latest detections and queue a base velocity command.

        The normalized commands are scaled by base_speed, so the base never exceeds the selected motion profile.
        The caller must call robot.push_command() to send the command.

        Args:
            people_3d_info: Detected people keyed by "<camera>_<id>", each with 'median_3d', 'closest_median_dist',
                'u_proj' and optionally 'orig_w'.
            orig_w: The image width in pixels, used when a person's info has no 'orig_w'.

        Returns:
            The key of the followed person, or None when no one is followed.
        """
        if self.state == State.INITIALIZE:
            if len(people_3d_info) > 0:
                self.state = State.FIND_PERSON
                
        if self.state == State.FIND_PERSON:
            closest_dist = float('inf')
            closest_id = None
            for pid, info in people_3d_info.items():
                if info['closest_median_dist'] < closest_dist:
                    closest_dist = info['closest_median_dist']
                    closest_id = pid
            
            if closest_id is not None:
                self.target_person_id = closest_id
                self.last_target_pos = people_3d_info[closest_id]['median_3d']
                print(f"Targeting person {closest_id} at planar distance {closest_dist:.2f}m")
                self.state = State.FOLLOW_PERSON
                
        if self.state in [State.FOLLOW_PERSON, State.STOPPED]:
            if self.target_person_id not in people_3d_info:
                print("Target person lost! Re-evaluating...")
                self.stop()
                self.state = State.FIND_PERSON
                return
                
            target_info = people_3d_info[self.target_person_id]
            current_pos = target_info['median_3d']
            closest_dist = target_info['closest_median_dist']
            u_proj = target_info['u_proj']
            
            # Jump warning
            if self.last_target_pos is not None:
                jump_dist = np.linalg.norm(current_pos - self.last_target_pos)
                if jump_dist > config.TARGET_JUMP_WARN_THRESH_M:
                    print(f"WARNING: Target jumped by {jump_dist:.2f}m!")
            self.last_target_pos = current_pos
            
            # Use orig_w from target_info if present, else fall back to the argument
            w = target_info.get('orig_w', orig_w)
            if w is None:
                w = 1280
                
            # Rotation
            # Rotate the robot to keep the person in the center of the image.
            # horizontal_error is the normalized position of the person in the image. 0 means center, -1 means left, 1 means right.
            horizontal_error = (u_proj - (w / 2.0)) / (w / 2.0)
            vtheta = -config.KP_ROT * horizontal_error
            
            # State transition and Translation
            if closest_dist <= config.TARGET_STOP_DIST_M:
                if self.state != State.STOPPED:
                    print(f"Reached target (planar distance {closest_dist:.2f}m <= {config.TARGET_STOP_DIST_M}m). Stopping.")
                    self.state = State.STOPPED
                vx = 0.0
                vy = 0.0
            else:
                if self.state == State.STOPPED:
                    print(f"Target moved away (planar distance {closest_dist:.2f}m > {config.TARGET_STOP_DIST_M}m). Following.")
                    self.state = State.FOLLOW_PERSON
                
                # Compute translation
                # vector from base origin to current_pos in base XY
                dx = current_pos[0]
                dy = current_pos[1]
                
                dist = np.sqrt(dx**2 + dy**2)
                
                unit_dx = dx/dist
                unit_dy = dy/dist

                # At this distance, the maximum speed of 1.0 should be achieved.
                max_distance = config.DISTANCE_THAT_RESULTS_IN_MAX_SPEED_M
                if dist > 0.01:
                    scale = min(1.0, dist / max_distance)
                    dir_x = unit_dx * scale
                    dir_y = unit_dy * scale
                    
                    vx = config.KP_TRANS * dir_x
                    vy = config.KP_TRANS * dir_y
                    
                else:
                    vx = 0.0
                    vy = 0.0
            
            # This controller outputs a normalized angular velocity between -1 and 1, and a translation velocity 
            # vector with a magnitude between 0 and 1.
            if config.DEBUG:
                print(f"Sending command: vx={vx:.2f}, vy={vy:.2f}, vtheta={vtheta:.2f}")
                print(f"Magnitude of the translational velocity command: {np.sqrt(vx**2 + vy**2):.2f}")
            speed = self.base_speed
            self.robot.base.set_velocity(float(vx) * speed.vel_xy_m, float(vy) * speed.vel_xy_m,
                                         float(vtheta) * speed.vel_w_r, a_m=speed.accel_xy_m, a_r=speed.accel_w_r)
            
            # Return targeted state so visualization can reflect it
            return self.target_person_id
        
        return None

def main() -> None:
    """
    Parse the arguments, connect to the robot, and follow the closest person until interrupted.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(
        description="Follow a person using SAM 3.1 and Omnidirectional Base. This moves the robot's base!")
    add_sensor_args(parser)
    add_speed_arg(parser)
    parser.add_argument('--disable-rate-print', action='store_true', help='Disable printing of the receiving rate.')
    parser.add_argument('--prompt', type=str, default='people', help='Prompt for SAM 3.1 segmentation (default: people).')
    args = parser.parse_args()
    
    print(f"Initializing SAM 3.1 Pipeline (Tracking: True, Prompt: {args.prompt})...")
    try:
        pipeline = ContinuousSAM3VideoPipeline(prompt=args.prompt)
        tracker = SegmentedObjectTracker(pipeline, args.prompt)
    except Exception as e:
        print(f"Error initializing SAM 3.1 pipeline: {e}")
        return
        
    print(f"Connecting to {args.robot_ip or 'this robot'}...")
    robot = connect_to_robot(args.robot_ip)
    base_speed = get_base_speed(args.speed)
    print(f"Speed '{args.speed}': up to {base_speed.vel_xy_m:.2f} m/s and {base_speed.vel_w_r:.2f} rad/s.")
    fsm = FollowPersonFSM(robot, base_speed)
    
    print("Initializing ReRun...")
    rr.init("Stretch Follow Person Demo", spawn=False)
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
        rrb.BlueprintPanel(),
        rrb.TimePanel(),
    )
    rr.send_blueprint(blueprint)

    print("Receiving stream... Press 'Ctrl+C' to exit.")
    
    last_print_time = time.time()
    frames_received = 0
    
    try:
        for frames, joint_states in stream_rgbd(robot.sensors, args.camera):
            frames_received += 1
            log_joint_states(joint_states)
            
            all_people_3d_info = {}
            
            for frame in frames:
                visualize_rgbd(frame)
    
                people_3d_info, orig_w, orig_h = tracker.process_frame(frame)
                for pid, info in people_3d_info.items():
                    info['orig_w'] = orig_w
                    all_people_3d_info[f"{frame.camera}_{pid}"] = info
            
            # --- FSM Update ---
            target_id_str = fsm.update(all_people_3d_info)
            robot.push_command()
            
            if target_id_str is not None:
                try:
                    target_c_name, target_pid = target_id_str.split('_', 1)
                    rr.log(f"SegmentedPeople/{target_c_name}/person_{target_pid}_center/status", rr.TextDocument(f"TARGET ({fsm.state.name})"))
                except ValueError:
                    pass
            
            # Print stats
            current_time = time.time()
            elapsed = current_time - last_print_time
            if elapsed >= 1.0:
                if not args.disable_rate_print:
                    hz = frames_received / elapsed
                    print(f"Rate: {hz:.2f} Hz | FSM State: {fsm.state.name}")
                frames_received = 0
                last_print_time = current_time
                
    except KeyboardInterrupt:
        pass
    except SensorError as e:
        print(f"Stopping the robot, because its sensors are not available: {e}")
    finally:
        fsm.stop()
        disconnect_from_robot(robot)
        print("\nStopped.")

if __name__ == "__main__":
    main()
