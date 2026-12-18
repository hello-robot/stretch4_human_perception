"""Getting RGB-D frames and joint states from the robot. Shared by the examples."""
import rerun as rr

from shared_rgbd import UprightRGBD

try:
    from stretch4_body.subsystem.sensors import SensorClient, SensorError
except ImportError as error:
    raise SystemExit(f"Error: these examples need a stretch4_body that has stretch4_body.subsystem.sensors ({error}).")

CAMERAS = {
    "left": ["left"],
    "right": ["right"],
    "center": ["center"],
    "left_right": ["left", "right"],
    "all": ["left", "right", "center"],
}


def add_sensor_args(parser):
    parser.add_argument('--robot_ip', type=str, default=None,
                        help="IP address of the robot, when running this on another computer. Its stretch_body_server must "
                             "have network access enabled.")
    parser.add_argument('--camera', choices=list(CAMERAS), default='left', help='Which head camera(s) to use (default: left).')


def stream_rgbd(sensors: SensorClient, camera: str):
    """Yields (frames, joint_states), with one UprightRGBD for each camera that `camera` stands for."""
    streams = []
    for name in CAMERAS[camera]:
        # The side cameras only need the lidar on their own side.
        streams.append(getattr(sensors, f"rgbd_{name}")(
            use_left_lidar=name != "right", use_right_lidar=name != "left", is_rotate=False))
    for sensor_frames in zip(*streams):
        yield [UprightRGBD.from_sensor_frame(frame) for frame in sensor_frames], sensor_frames[0].joint_states


def log_joint_states(joint_states: dict):
    rr.set_time("timestamp", timestamp=joint_states["timestamp"])
    rr.log("Telemetry/LiftArm/Lift", rr.Scalars(joint_states["lift"]["pos"]))
    rr.log("Telemetry/LiftArm/Arm", rr.Scalars(joint_states["arm"]["pos"]))
    if "stretch_gripper" in joint_states:
        rr.log("Telemetry/LiftArm/Gripper", rr.Scalars(joint_states["stretch_gripper"]["pos_pct"]))
    for joint in ("yaw", "pitch", "roll"):
        if f"wrist_{joint}" in joint_states:
            rr.log(f"Telemetry/Wrist/{joint.capitalize()}", rr.Scalars(joint_states[f"wrist_{joint}"]["pos"]))
