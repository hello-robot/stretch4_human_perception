#!/usr/bin/env python3
import argparse
import time
import sys
import os
import numpy as np
from enum import Enum

import rerun as rr
import rerun.blueprint as rrb
from stretch4_kinematics.state import StretchJointPositions

# Ensure the root directory is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stretch4_human_pose_estimation.sam3_body_segmentation import ContinuousSAM3VideoPipeline
from shared_perception import SegmentedObjectTracker
from shared_rgbd import visualize_rgbd
from shared_robot_control import (
    BaseSpeed,
    LiftSpeed,
    add_speed_arg,
    connect_to_robot,
    disconnect_from_robot,
    get_base_speed,
    get_lift_speed,
    get_motion_profile_name,
)
from shared_robot_io import (
    SensorError,
    add_sensor_args,
    log_joint_states,
    stream_rgbd,
)

import fist_bump_demo_config as config

# The link between the fingertips, which is what touches the hand.
GRASP_CENTER = 'grasp_center_link'
ARM_JOINTS = ('lift', 'arm', 'wrist_yaw', 'wrist_pitch', 'wrist_roll')

class State(Enum):
    INITIALIZE = 0
    FIND_HAND = 1
    GET_READY_TO_FIST_BUMP = 2
    FIST_BUMP = 3
    EXPLODE = 4
    STOPPED = 5

def grasp_center_in_base(flying_gripper, joint_states):
    """Position and rotation matrix of the grasp center, relative to `base_link` like the points of the RGB-D frames.
    The rotation's columns are forward, left and up as seen from the gripper."""
    q = StretchJointPositions(**{joint: joint_states[joint]['pos'] for joint in ARM_JOINTS})
    base_link = flying_gripper.get_pose(tool_frame='base_link', joint_positions=q)
    grasp_center = np.linalg.inv(base_link) @ flying_gripper.get_pose(tool_frame=GRASP_CENTER, joint_positions=q)
    return grasp_center[:3, 3], grasp_center[:3, :3]

class FistBumpFSM:
    """
    State machine that tracks a hand with the lift and base, then reaches out to fist-bump it.

    Commands are computed as fractions between -1.0 and 1.0 and scaled by the selected motion profile: the lift's speed
    for the lift and the gripper's reach, and the base's rotational speed for the base.

    Attributes:
        state: The current state of the demo.
        robot: The RobotClient that the commands go to.
        flying_gripper: The robot's FlyingGripper, which moves the grasp center in Cartesian space.
        base_speed: The base's limits that a rotation command of 1.0 maps to.
        lift_speed: The lift's limits that a lift or reach command of 1.0 maps to.
        init_sent_at: When the INITIALIZE pose was last commanded, or None.
        gripper_target: The last commanded gripper opening in percent, or None.
        target_hand_id: The key of the tracked hand, or None.
        retract_start_time: When the EXPLODE retraction started.
        fist_bump_start_time: When the FIST_BUMP reach started.
        last_dist_to_gripper: The hand's previous distance to the grasp center in meters, or None.
        last_dist_time: When last_dist_to_gripper was measured, or None.
        smoothed_approach_velocity: The hand's smoothed approach speed toward the gripper in m/s.
        ema_hand_height: The hand's smoothed height in meters, the baseline for the raise gesture, or None.
    """

    def __init__(self, robot, base_speed: BaseSpeed, lift_speed: LiftSpeed):
        """
        Initialize the demo in the INITIALIZE state.

        Args:
            robot: A started and homed RobotClient.
            base_speed: The base's limits that a rotation command of 1.0 maps to.
            lift_speed: The lift's limits that a lift or reach command of 1.0 maps to.
        """
        self.state = State.INITIALIZE
        self.robot = robot
        self.flying_gripper = robot.end_of_arm.gripper.flying_gripper
        self.base_speed = base_speed
        self.lift_speed = lift_speed
        self.init_sent_at = None
        self.gripper_target = None
        self.target_hand_id = None
        self.retract_start_time = 0.0
        self.fist_bump_start_time = 0.0
        
        # Approach velocity tracking
        self.last_dist_to_gripper = None
        self.last_dist_time = None
        self.smoothed_approach_velocity = 0.0
        
        # Gesture tracking
        self.ema_hand_height = None

    def stop(self):
        self.flying_gripper.stop()

    def send_initialize_command(self):
        speed_m, speed_r = config.INIT_SPEED_M_S, config.INIT_SPEED_RAD_S
        self.robot.lift.move_to(config.INIT_TARGET_LIFT_M, speed_m)
        self.robot.arm.move_to(config.INIT_TARGET_ARM_M, speed_m)
        self.robot.end_of_arm.move_to('wrist_yaw', np.radians(config.INIT_TARGET_WRIST_YAW_DEG), speed_r)
        self.robot.end_of_arm.move_to('wrist_pitch', np.radians(config.INIT_TARGET_WRIST_PITCH_DEG), speed_r)
        self.robot.end_of_arm.move_to('wrist_roll', np.radians(config.INIT_TARGET_WRIST_ROLL_DEG), speed_r)

    def send_gripper_command(self, pos_pct):
        if pos_pct != self.gripper_target and 'stretch_gripper' in self.robot.end_of_arm.joints:
            self.robot.end_of_arm.move_to('stretch_gripper', pos_pct, config.GRIPPER_SPEED, config.GRIPPER_ACCEL)
            self.gripper_target = pos_pct

    def send_explode_command(self):
        self.send_reach_command(*config.EXPLODE_VELOCITY_CMD)
        self.send_gripper_command(config.GRIPPER_OPEN_POS_PCT)

    def send_reach_command(self, vx: float, vy: float, vz: float) -> None:
        """
        Move the gripper forward, left and up as seen from the gripper, but level with the floor.

        The gripper keeps its orientation, and the base only rotates. A command of 1.0 moves the gripper at the lift's
        speed under the selected motion profile.

        Args:
            vx: Forward command, as a fraction of the lift's speed.
            vy: Leftward command, as a fraction of the lift's speed.
            vz: Upward command, as a fraction of the lift's speed.

        Returns:
            None.
        """
        self.flying_gripper.set_velocity(np.array([vx, vy, vz]) * self.lift_speed.vel_m, frame='level',
                                         tool_frame=GRASP_CENTER, allow_base_translation=False)

    def update(self, hands_3d_info: dict[str, dict], grasp_center_pos: np.ndarray | None,
               grasp_center_rot: np.ndarray | None, joint_state: dict | None) -> str | None:
        """
        Advance the state machine with the latest detections and queue the matching joint commands.

        The caller must call robot.push_command() to send the commands.

        Args:
            hands_3d_info: Detected hands keyed by "<camera>_<id>", each with a 'median_3d' position in the base frame.
            grasp_center_pos: The grasp center's position in the base frame, or None if the joint states are missing.
            grasp_center_rot: The grasp center's rotation matrix in the base frame, whose columns are forward, left and
                up as seen from the gripper, or None.
            joint_state: The robot's joint states keyed by joint name, or None.

        Returns:
            The key of the tracked hand, or None when no hand is tracked.
        """
        if self.state == State.INITIALIZE:
            if joint_state is None:
                return None
                
            # Targets: Lift = 0.80m, Arm = 0.01m, Wrist Pitch = 0 deg, Wrist Roll = 0 deg, Wrist Yaw = 45 deg
            target_lift = config.INIT_TARGET_LIFT_M
            target_arm = config.INIT_TARGET_ARM_M
            target_yaw = np.radians(config.INIT_TARGET_WRIST_YAW_DEG)
            target_pitch = np.radians(config.INIT_TARGET_WRIST_PITCH_DEG)
            target_roll = np.radians(config.INIT_TARGET_WRIST_ROLL_DEG)
            
            curr_lift = joint_state['lift']['pos']
            curr_arm = joint_state['arm']['pos']
            curr_yaw = joint_state['wrist_yaw']['pos']
            curr_pitch = joint_state['wrist_pitch']['pos']
            curr_roll = joint_state['wrist_roll']['pos']
            
            err_lift = target_lift - curr_lift
            err_arm = target_arm - curr_arm
            err_yaw = target_yaw - curr_yaw
            err_pitch = target_pitch - curr_pitch
            err_roll = target_roll - curr_roll
            
            # Check if within tolerance
            if (abs(err_lift) < config.INIT_TOLERANCE_M and 
                abs(err_arm) < config.INIT_TOLERANCE_M and 
                abs(err_yaw) < np.radians(config.INIT_TOLERANCE_DEG) and 
                abs(err_pitch) < np.radians(config.INIT_TOLERANCE_DEG) and 
                abs(err_roll) < np.radians(config.INIT_TOLERANCE_DEG)):
                
                print("INITIALIZE complete. Transitioning to FIND_HAND.")
                self.init_sent_at = None
                self.state = State.FIND_HAND
            else:
                # The joints go there by themselves. This is repeated in case something stopped them on the way.
                if self.init_sent_at is None or time.time() - self.init_sent_at > config.INIT_RESEND_S:
                    self.send_initialize_command()
                    self.send_gripper_command(config.GRIPPER_CLOSE_POS_PCT)
                    self.init_sent_at = time.time()
                return None
                
        if self.state == State.FIND_HAND:
            if grasp_center_pos is None:
                return None
                
            closest_dist = float('inf')
            closest_id = None
            for hid, info in hands_3d_info.items():
                hand_pos = info['median_3d']
                dist_to_gripper = np.linalg.norm(hand_pos - grasp_center_pos)
                if dist_to_gripper < closest_dist:
                    closest_dist = dist_to_gripper
                    closest_id = hid
            
            if closest_id is not None:
                self.target_hand_id = closest_id
                self.ema_hand_height = hands_3d_info[closest_id]['median_3d'][2]
                print(f"Targeting hand {closest_id} at distance {closest_dist:.2f}m from gripper (Initial Height: {self.ema_hand_height:.2f}m)")
                self.state = State.GET_READY_TO_FIST_BUMP
                
        if self.state == State.GET_READY_TO_FIST_BUMP:
            if self.target_hand_id not in hands_3d_info or grasp_center_pos is None:
                print("Target hand lost! Re-evaluating...")
                self.stop()
                self.state = State.FIND_HAND
                return None
                
            target_info = hands_3d_info[self.target_hand_id]
            current_hand_pos = target_info['median_3d']
            
            dist_to_gripper = np.linalg.norm(current_hand_pos - grasp_center_pos)
            
            vec = current_hand_pos - grasp_center_pos
            error_y = np.dot(vec, grasp_center_rot[:, 1])
            error_z = np.dot(vec, grasp_center_rot[:, 2])
            
            vec_mag = np.linalg.norm(vec)
            if vec_mag > 0:
                vec_norm = vec / vec_mag
                cos_theta = np.clip(np.dot(vec_norm, grasp_center_rot[:, 0]), -1.0, 1.0)
                angle_to_hand = np.arccos(cos_theta)
            else:
                angle_to_hand = 0.0
                
            # Approach velocity calculation
            current_time = time.time()
            if self.last_dist_to_gripper is not None and self.last_dist_time is not None:
                dt = current_time - self.last_dist_time
                if dt > 0:
                    v_app = (self.last_dist_to_gripper - dist_to_gripper) / dt
                    self.smoothed_approach_velocity = 0.8 * self.smoothed_approach_velocity + 0.2 * v_app
                    
            self.last_dist_to_gripper = dist_to_gripper
            self.last_dist_time = current_time
            
            is_close_enough = dist_to_gripper < config.START_FIST_BUMP_MAX_DIST_M
            is_moving_toward = config.ENABLE_APPROACH_VELOCITY_TRIGGER and \
                               (dist_to_gripper < config.START_FIST_BUMP_MAX_TRACKING_DIST_M) and \
                               (self.smoothed_approach_velocity > config.START_FIST_BUMP_APPROACH_VEL_M_S)
                               
            # Adaptive baseline for hand height gesture
            current_height = current_hand_pos[2]
            if self.ema_hand_height is None:
                self.ema_hand_height = current_height
            else:
                alpha = config.HAND_HEIGHT_EMA_ALPHA
                self.ema_hand_height = (1.0 - alpha) * self.ema_hand_height + alpha * current_height
                
            is_raised_enough = current_height >= (self.ema_hand_height + config.START_FIST_BUMP_RAISE_HAND_M)
            
            if angle_to_hand < np.radians(config.START_FIST_BUMP_MAX_ANGLE_DEG) and is_raised_enough and (is_close_enough or is_moving_toward):
                if is_moving_toward and not is_close_enough:
                    print(f"Proactive tracking aligned! (Approach vel: {self.smoothed_approach_velocity:.2f} m/s). Ready to Fist Bump.")
                else:
                    print("Tracking aligned! Ready to Fist Bump.")
                self.state = State.FIST_BUMP
                self.fist_bump_start_time = time.time()
                # DO NOT RETURN, ALLOW FALL THROUGH TO FIST_BUMP
            else:
                kp_lift = config.PROPORTIONAL_GAIN_TRACKING_LIFT
                kp_base = config.PROPORTIONAL_GAIN_TRACKING_BASE
                v_lift = kp_lift * error_z
                v_theta = kp_base * error_y
                
                # Cap the commands at the selected motion profile's speeds
                v_lift = max(-1.0, min(1.0, v_lift))
                v_theta = max(-1.0, min(1.0, v_theta))
                
                self.robot.lift.set_velocity(v_lift * self.lift_speed.vel_m, a_m=self.lift_speed.accel_m)
                self.robot.base.set_velocity(0, 0, v_theta * self.base_speed.vel_w_r, a_r=self.base_speed.accel_w_r)
                return self.target_hand_id
                
        if self.state == State.FIST_BUMP:
            if time.time() - self.fist_bump_start_time > config.FIST_BUMP_TIMEOUT_S:
                print("Fist bump timed out. Returning to INITIALIZE.")
                self.stop()
                self.state = State.INITIALIZE
                return None
                
            if self.target_hand_id not in hands_3d_info or grasp_center_pos is None:
                print("Target hand lost! Re-evaluating...")
                self.stop()
                self.state = State.FIND_HAND
                return None
                
            target_info = hands_3d_info[self.target_hand_id]
            current_hand_pos = target_info['median_3d']
            
            dist_to_gripper = np.linalg.norm(current_hand_pos - grasp_center_pos)
            
            if dist_to_gripper <= config.EXPLODE_TRIGGER_DISTANCE_M:
                print("EXPLODING FIST BUMP! Retracting...")
                self.state = State.EXPLODE
                self.retract_start_time = time.time()
                self.send_explode_command()
                return self.target_hand_id
                
            # Move in a straight line, along axes that are level with the floor
            yaw = np.arctan2(grasp_center_rot[1, 0], grasp_center_rot[0, 0])
            R_proj = np.array([
                [np.cos(yaw), np.sin(yaw), 0],
                [-np.sin(yaw), np.cos(yaw), 0],
                [0, 0, 1]
            ])
            error_proj = R_proj @ (current_hand_pos - grasp_center_pos)
            
            kp = config.PROPORTIONAL_GAIN_REACH
            vx = kp * error_proj[0]
            vy = kp * error_proj[1]
            vz = kp * error_proj[2]
            
            mag = np.linalg.norm([vx, vy, vz])
            if mag > 1.0:
                vx = vx / mag
                vy = vy / mag
                vz = vz / mag
                
            self.send_reach_command(vx, vy, vz)
            return self.target_hand_id
            
        if self.state == State.EXPLODE:
            time_in_explode = time.time() - self.retract_start_time
            if time_in_explode >= (config.EXPLODE_DURATION_S + config.EXPLODE_WAIT_S):
                print("Explode and wait complete. Returning to INITIALIZE.")
                self.state = State.INITIALIZE
                self.stop()
            elif time_in_explode >= config.EXPLODE_DURATION_S:
                # Still in EXPLODE but waiting
                self.stop()
            else:
                self.send_explode_command()
                
        return self.target_hand_id

def main() -> None:
    """
    Parse the arguments, connect to the robot, and run the fist bump demo until interrupted.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description="Fist bump demo using SAM 3.1. This moves the robot!")
    add_sensor_args(parser)
    parser.add_argument('--disable-rate-print', action='store_true', help='Disable printing of the receiving rate.')
    parser.add_argument('--prompt', type=str, default=config.DEFAULT_PROMPT, help=f'Prompt for SAM 3.1 segmentation (default: {config.DEFAULT_PROMPT}).')
    add_speed_arg(parser)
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
    if not robot.is_homed():
        robot.stop()
        print("Error: the robot is not homed. Run stretch_robot_home on it first.")
        return
    flying_gripper = robot.end_of_arm.gripper.flying_gripper
    # The joints' limits follow --speed, so that they do not slow the reach below the lift's speed.
    flying_gripper.set_motion_profile(get_motion_profile_name(args.speed))
    base_speed = get_base_speed(args.speed)
    lift_speed = get_lift_speed(args.speed)
    print(f"Speed '{args.speed}': lift and reach up to {lift_speed.vel_m:.2f} m/s, "
          f"base rotation up to {base_speed.vel_w_r:.2f} rad/s.")
    fsm = FistBumpFSM(robot, base_speed, lift_speed)
    
    print("Initializing ReRun...")
    rr.init("Stretch Fist Bump Demo", spawn=False)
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
            rrb.Spatial3DView(name="Base Frame", origin="/", contents=["+ Pointclouds/base_frame/**", "+ BodyPredictions/**"]),
            rrb.Spatial3DView(name="Segmented Hands", origin="/", contents=["+ SegmentedPeople/**", "+ BodyPredictions/link_grasp_center", "+ BodyPredictions/link_grasp_center_frame"])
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

    print("Receiving stream... Press 'Ctrl+C' to exit.")
    
    last_print_time = time.time()
    frames_received = 0
    
    try:
        for frames, joint_states in stream_rgbd(robot.sensors, args.camera):
            frames_received += 1
            
            grasp_center_pos = None
            grasp_center_rot = None
            
            # Log Joint States and calculate kinematics
            log_joint_states(joint_states)
            
            if all(joint in joint_states for joint in ARM_JOINTS):
                grasp_center_pos, grasp_center_rot = grasp_center_in_base(flying_gripper, joint_states)
                rotation = grasp_center_rot
                
                rr.log("BodyPredictions/link_grasp_center", rr.Points3D([grasp_center_pos], colors=[[255, 255, 0]], radii=[config.GRASP_CENTER_SPHERE_RADIUS_M]))
                axes_length = config.GRASP_CENTER_FRAME_AXIS_LENGTH_M
                axes_radius = config.GRASP_CENTER_FRAME_AXIS_RADIUS_M
                rr.log("BodyPredictions/link_grasp_center_frame", rr.Arrows3D(
                    origins=[grasp_center_pos, grasp_center_pos, grasp_center_pos],
                    vectors=[
                        rotation[:, 0] * axes_length,
                        rotation[:, 1] * axes_length,
                        rotation[:, 2] * axes_length
                    ],
                    colors=[
                        [255, 0, 0],   # Red x-axis
                        [0, 255, 0],   # Green y-axis
                        [0, 0, 255]    # Blue z-axis
                    ],
                    radii=[axes_radius, axes_radius, axes_radius]
                ))

            all_hands_3d_info = {}
            
            for frame in frames:
                c_name = frame.camera
                
                if grasp_center_pos is not None:
                    axes_length = config.GRASP_CENTER_FRAME_AXIS_LENGTH_M
                    pts_to_project = np.array([grasp_center_pos,
                                               grasp_center_pos + rotation[:, 0] * axes_length,
                                               grasp_center_pos + rotation[:, 1] * axes_length,
                                               grasp_center_pos + rotation[:, 2] * axes_length])
                    img_pts, depths = frame.project(pts_to_project)
                    
                    if depths[0] > 0:
                        Z = depths[0]
                        f_x = frame.focal_length
                        pixel_radius = max(1.0, (config.GRASP_CENTER_SPHERE_RADIUS_M * f_x) / Z)
                        rr.log(f"Cameras/{c_name}/predicted_robot_body_overlay/link_grasp_center", rr.Points2D(img_pts[0:1], colors=[[255, 255, 0]], radii=[pixel_radius]))
                        
                        if np.all(depths > 0):
                            pixel_axis_radius = max(1.0, (config.GRASP_CENTER_FRAME_AXIS_RADIUS_M * f_x) / Z)
                            strips = [
                                [img_pts[0], img_pts[1]],
                                [img_pts[0], img_pts[2]],
                                [img_pts[0], img_pts[3]]
                            ]
                            colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255]]
                            rr.log(f"Cameras/{c_name}/predicted_robot_body_overlay/link_grasp_center_frame", rr.LineStrips2D(
                                strips, colors=colors, radii=[pixel_axis_radius, pixel_axis_radius, pixel_axis_radius]
                            ))

                visualize_rgbd(frame)

                hands_3d_info, orig_w, orig_h = tracker.process_frame(frame)
                for hid, info in hands_3d_info.items():
                    all_hands_3d_info[f"{c_name}_{hid}"] = info
            
            # --- FSM Update ---
            robot.pull_status()  # For the flying gripper
            target_id_str = fsm.update(all_hands_3d_info, grasp_center_pos, grasp_center_rot, joint_states)
            robot.push_command()
            
            if target_id_str is not None:
                try:
                    target_c_name, target_hid = target_id_str.split('_', 1)
                    rr.log(f"SegmentedPeople/{target_c_name}/person_{target_hid}_center/status", rr.TextDocument(f"TARGET ({fsm.state.name})"))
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
