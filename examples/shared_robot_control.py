"""Connects to the robot and moves it for the examples, through stretch4_body's RobotClient.

The examples send a new velocity for every set of camera images. If those stop coming, for example because the cameras,
the network or the example itself stalled, the robot's motors stop by themselves after about 1 second.
"""
import argparse
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stretch4_body.core.gamepad_enums import MotionProfile

# The --speed choices, named after stretch4_body's MotionProfile members. 'medium' is 'default' in robot_params.
SPEED_CHOICES = ('slow', 'medium', 'fast', 'max')


@dataclass(frozen=True)
class BaseSpeed:
    """
    The base's velocity and acceleration limits under one of the robot's motion profiles.

    Attributes:
        vel_xy_m: Translational speed in m/s.
        accel_xy_m: Translational acceleration in m/s^2.
        vel_w_r: Rotational speed in rad/s.
        accel_w_r: Rotational acceleration in rad/s^2.
    """

    vel_xy_m: float
    accel_xy_m: float
    vel_w_r: float
    accel_w_r: float


@dataclass(frozen=True)
class LiftSpeed:
    """
    The lift's velocity and acceleration limits under one of the robot's motion profiles.

    Attributes:
        vel_m: Speed in m/s.
        accel_m: Acceleration in m/s^2.
    """

    vel_m: float
    accel_m: float


def add_speed_arg(parser: argparse.ArgumentParser) -> None:
    """
    Add a --speed argument that selects one of the robot's motion profiles.

    Args:
        parser: The parser to add the argument to.

    Returns:
        None.
    """
    parser.add_argument('--speed', choices=SPEED_CHOICES, default='slow',
                        help="The robot's motion profile to move at, from its robot_params (default: slow).")


def get_base_speed(speed: str) -> BaseSpeed:
    """
    Look up the base's limits for a motion profile in the connected robot's parameters.

    Call this after connect_to_robot(), which loads the robot's parameters into stretch4_body's RobotParams.

    Args:
        speed: One of SPEED_CHOICES.

    Returns:
        The base's velocity and acceleration limits under that profile.
    """
    from stretch4_body.utils.stretch_pose_models import RobotJoints

    vel_xy_m, accel_xy_m, vel_w_r, accel_w_r = RobotJoints.base.get_base_params(_get_motion_profile(speed))
    return BaseSpeed(vel_xy_m=vel_xy_m, accel_xy_m=accel_xy_m, vel_w_r=vel_w_r, accel_w_r=accel_w_r)


def get_lift_speed(speed: str) -> LiftSpeed:
    """
    Look up the lift's limits for a motion profile in the connected robot's parameters.

    Call this after connect_to_robot(), which loads the robot's parameters into stretch4_body's RobotParams.

    Args:
        speed: One of SPEED_CHOICES.

    Returns:
        The lift's velocity and acceleration limits under that profile.
    """
    from stretch4_body.utils.stretch_pose_models import RobotJoints

    vel_m, accel_m = RobotJoints.lift.get_joint_params(_get_motion_profile(speed))
    return LiftSpeed(vel_m=vel_m, accel_m=accel_m)


def get_motion_profile_name(speed: str) -> str:
    """
    Translate a --speed choice to the motion profile's name in robot_params, such as for
    FlyingGripper.set_motion_profile().

    Args:
        speed: One of SPEED_CHOICES.

    Returns:
        The profile's robot_params name: 'slow', 'default', 'fast' or 'max'.
    """
    return _get_motion_profile(speed).get_name()


def _get_motion_profile(speed: str) -> "MotionProfile":
    """
    Translate a --speed choice to stretch4_body's MotionProfile.

    stretch4_body is imported here rather than at the top, because importing it fails without the fleet variables that
    connect_to_robot() checks for.

    Args:
        speed: One of SPEED_CHOICES.

    Returns:
        The MotionProfile member with the same name.
    """
    from stretch4_body.core.gamepad_enums import MotionProfile

    return MotionProfile[speed.upper()]


def connect_to_robot(robot_ip: str | None):
    """A started RobotClient for the robot at `robot_ip`, or for this robot with None."""
    if not os.environ.get("HELLO_FLEET_PATH") or not os.environ.get("HELLO_FLEET_ID"):
        raise SystemExit("Error: HELLO_FLEET_PATH and HELLO_FLEET_ID are not set. Moving a robot needs a copy of its "
                         "parameter files on this computer. See 'Moving the robot from a desktop' in the README.")
    from stretch4_body.robot.robot_client import RobotClient

    robot = RobotClient(ip_address=robot_ip)
    if not robot.startup():
        raise SystemExit("Error: could not connect to the robot.")
    tool = robot.status['server'].get('tool')
    if tool is not None and tool != robot.params['tool']:
        robot.stop()
        raise SystemExit(f"Error: the robot has the tool {tool}, but this computer's parameter files for it say "
                         f"{robot.params['tool']}. Copy them from the robot again.")
    robot.set_guarded_contact_sensitivity('default')
    robot.push_command()  # Exits with an explanation if another program on this computer controls the robot.
    return robot


def disconnect_from_robot(robot):
    """Sends the stop commands that are queued, and disconnects once the robot has slowed down."""
    robot.push_command()
    time.sleep(0.5)  # RobotClient.stop() lets the wheels roll freely.
    robot.stop()
