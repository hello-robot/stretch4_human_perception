"""Connects to the robot and moves it for the examples, through stretch4_body's RobotClient.

The examples send a new velocity for every set of camera images. If those stop coming, for example because the cameras,
the network or the example itself stalled, the robot's motors stop by themselves after about 1 second.
"""
import os
import time

# The speeds of a command of 1.0.
TRANSLATION_M_S = 0.15
ROTATION_RAD_S = 0.5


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
