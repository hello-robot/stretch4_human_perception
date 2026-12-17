#!/usr/bin/env python3
import argparse
import time
import sys
import os
import numpy as np
from enum import Enum

import rerun as rr
import rerun.blueprint as rrb
import pinocchio as pin

# Ensure the root directory is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stretch4_human_pose_estimation.sam3_body_segmentation import ContinuousSAM3VideoPipeline
from shared_perception import SegmentedObjectTracker
from shared_rgbd import visualize_rgbd
from shared_robot_io import (
    SensorClient,
    SensorError,
    add_command_args,
    add_sensor_args,
    check_command_args,
    log_joint_states,
    open_command_socket,
    stream_rgbd,
)

import fist_bump_demo_config as config

class State(Enum):
    INITIALIZE = 0
    FIND_HAND = 1
    GET_READY_TO_FIST_BUMP = 2
    FIST_BUMP = 3
    EXPLODE = 4
    STOPPED = 5

class FistBumpFSM:
    def __init__(self, cmd_socket, max_speed):
        self.state = State.INITIALIZE
        self.cmd_socket = cmd_socket
        self.target_hand_id = None
        self.retract_start_time = 0.0
        self.fist_bump_start_time = 0.0
        self.max_speed = max_speed
        
        # Approach velocity tracking
        self.last_dist_to_gripper = None
        self.last_dist_time = None
        self.smoothed_approach_velocity = 0.0
        
        # Gesture tracking
        self.ema_hand_height = None

    def send_zero_command(self):
        cmd = {
            'control_mode': 3,
            'joint_velocity_commands': {
                'base_x': 0.0,
                'base_y': 0.0,
                'base_theta': 0.0
            }
        }
        self.cmd_socket.send_pyobj(cmd)

    def send_velocity_command(self, j_cmds):
        cmd = {
            'control_mode': 3,
            'joint_velocity_commands': j_cmds
        }
        self.cmd_socket.send_pyobj(cmd)

    def send_velocity_and_grip_command(self, j_cmds, grip_pct):
        cmd = {
            'control_mode': 3,
            'joint_velocity_commands': j_cmds,
            'grip': {
                'pos_pct': grip_pct,
                'speed': config.GRIPPER_SPEED,
                'accel': config.GRIPPER_ACCEL
            }
        }
        self.cmd_socket.send_pyobj(cmd)
        
    def send_explode_command(self):
        cmd = {
            'control_mode': 1,
            'v_desired': config.EXPLODE_VELOCITY_CMD,
            'rot_change': [0.0, 0.0, 0.0],
            'grip': {
                'pos_pct': config.GRIPPER_OPEN_POS_PCT,
                'speed': config.GRIPPER_SPEED,
                'accel': config.GRIPPER_ACCEL
            }
        }
        self.cmd_socket.send_pyobj(cmd)

    def send_reach_command(self, vx, vy, vz):
        cmd = {
            'control_mode': 4,
            'v_desired': [float(vx), float(vy), float(vz)]
        }
        print(f"Sending Mode 4 reach command: {cmd}")
        self.cmd_socket.send_pyobj(cmd)

    def update(self, hands_3d_info, grasp_center_pos, grasp_center_rot, joint_state):
        if self.state == State.INITIALIZE:
            if joint_state is None:
                return None
                
            # Removed standalone send_close_gripper_command() to prevent ZMQ dropping messages
            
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
                self.send_zero_command()
                self.state = State.FIND_HAND
            else:
                kp = config.PROPORTIONAL_GAIN_INIT
                j_cmds = {
                    'lift': kp * err_lift,
                    'arm': kp * err_arm,
                    'wrist_yaw': kp * err_yaw,
                    'wrist_pitch': -kp * err_pitch, # FIX FOR FUTURE ROBOTS
                    'wrist_roll': -kp * err_roll # FIX FOR FUTURE ROBOTS
                }
                self.send_velocity_and_grip_command(j_cmds, config.GRIPPER_CLOSE_POS_PCT)
                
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
                self.send_zero_command()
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
                v_lift = -kp_lift * error_z # Negated to fix tracking direction
                v_theta = -kp_base * error_y # Negated to fix tracking direction
                
                # Cap speeds for safety
                v_lift = max(-self.max_speed, min(self.max_speed, v_lift))
                v_theta = max(-self.max_speed, min(self.max_speed, v_theta))
                
                j_cmds = {
                    'lift': v_lift,
                    'base_theta': v_theta
                }
                self.send_velocity_command(j_cmds)
                return self.target_hand_id
                
        if self.state == State.FIST_BUMP:
            if time.time() - self.fist_bump_start_time > config.FIST_BUMP_TIMEOUT_S:
                print("Fist bump timed out. Returning to INITIALIZE.")
                self.send_zero_command()
                self.state = State.INITIALIZE
                return None
                
            if self.target_hand_id not in hands_3d_info or grasp_center_pos is None:
                print("Target hand lost! Re-evaluating...")
                self.send_zero_command()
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
                
            # Mode 4 Translation in Projected Gripper Frame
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
            if mag > self.max_speed:
                vx = (vx / mag) * self.max_speed
                vy = (vy / mag) * self.max_speed
                vz = (vz / mag) * self.max_speed
                
            self.send_reach_command(vx, vy, vz)
            return self.target_hand_id
            
        if self.state == State.EXPLODE:
            time_in_explode = time.time() - self.retract_start_time
            if time_in_explode >= (config.EXPLODE_DURATION_S + config.EXPLODE_WAIT_S):
                print("Explode and wait complete. Returning to INITIALIZE.")
                self.state = State.INITIALIZE
                self.send_zero_command()
            elif time_in_explode >= config.EXPLODE_DURATION_S:
                # Still in EXPLODE but waiting
                self.send_zero_command()
            else:
                self.send_explode_command()
                
        return self.target_hand_id

def main():
    parser = argparse.ArgumentParser(description="Fist bump demo using SAM 3.1 and Control Mode 4.")
    add_sensor_args(parser)
    add_command_args(parser)
    parser.add_argument('--disable-rate-print', action='store_true', help='Disable printing of the receiving rate.')
    parser.add_argument('--prompt', type=str, default=config.DEFAULT_PROMPT, help=f'Prompt for SAM 3.1 segmentation (default: {config.DEFAULT_PROMPT}).')
    parser.add_argument('--speed', type=str, choices=list(config.SPEED_MAP.keys()), default='low', help='Speeds of the joints')
    args = parser.parse_args()
    check_command_args(parser, args)
    
    print(f"Initializing SAM 3.1 Pipeline (Tracking: True, Prompt: {args.prompt})...")
    try:
        pipeline = ContinuousSAM3VideoPipeline(prompt=args.prompt)
        tracker = SegmentedObjectTracker(pipeline, args.prompt)
    except Exception as e:
        print(f"Error initializing SAM 3.1 pipeline: {e}")
        return
        
    pub_socket = open_command_socket(args.workstation_ip)
    sensors = SensorClient(ip_address=args.robot_ip)
    
    # The max_speed represents the max 'stick' input percentage sent to the hardware receiver
    fsm = FistBumpFSM(pub_socket, max_speed=config.SPEED_MAP[args.speed])
    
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

    # Load URDF model into Pinocchio to compute forward kinematics
    urdf_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "urdfs", "calder_ik.urdf")
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()
    q = pin.neutral(model) # Initialize the joint configuration vector to neutral
    
    grasp_center_frame_id = model.getFrameId("link_grasp_center") if model.existFrame("link_grasp_center") else None

    print("Receiving stream... Press 'Ctrl+C' to exit.")
    
    last_print_time = time.time()
    frames_received = 0
    
    try:
        for frames, joint_states in stream_rgbd(sensors, args.camera):
            frames_received += 1
            
            grasp_center_pos = None
            grasp_center_rot = None
            
            # Log Joint States and calculate kinematics
            log_joint_states(joint_states)
            
            # Update kinematics
            def update_joint(joint_name, val):
                if model.existJointName(joint_name):
                    idx = model.joints[model.getJointId(joint_name)].idx_q
                    q[idx] = val
            
            update_joint("joint_lift", joint_states['lift']['pos'])
            update_joint("joint_arm_l0", joint_states['arm']['pos'])
            update_joint("joint_wrist_yaw", joint_states['wrist_yaw']['pos'])
            update_joint("joint_wrist_pitch", -joint_states['wrist_pitch']['pos'])
            update_joint("joint_wrist_roll", -joint_states['wrist_roll']['pos'])
            
            pin.forwardKinematics(model, data, q)
            pin.updateFramePlacements(model, data)
            
            if grasp_center_frame_id is not None:
                grasp_center_pos = data.oMf[grasp_center_frame_id].translation
                grasp_center_rot = data.oMf[grasp_center_frame_id].rotation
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
            target_id_str = fsm.update(all_hands_3d_info, grasp_center_pos, grasp_center_rot, joint_states)
            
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
        fsm.send_zero_command()
        sensors.stop()
        print("\nStopped.")

if __name__ == "__main__":
    main()
