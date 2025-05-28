import numpy as np
import spatialmath as sm
from scipy.spatial.transform import Rotation as rot
import argparse
import logging
import roboticstoolbox as rtb
import spatialmath as sm
import math as m

name = "UR5"
robot = rtb.DHRobot(
    [
        rtb.RevoluteDH(d=0.1625, alpha=m.pi / 2.0, qlim=(-m.pi, m.pi)),             # J1
        rtb.RevoluteDH(a=-0.425, qlim=(-m.pi, m.pi)),                               # J2
        rtb.RevoluteDH(a=-0.3922, qlim=(-m.pi, m.pi)),                              # J3
        rtb.RevoluteDH(d=0.1333, alpha=m.pi / 2.0, qlim=(-m.pi, m.pi)),             # J4
        rtb.RevoluteDH(d=0.0997, alpha=-m.pi / 2.0, qlim=(-m.pi, m.pi)),            # J5
        rtb.RevoluteDH(d=0.0996, qlim=(-m.pi, m.pi)),                               # J6
    ],  name=name, base=sm.SE3.Rz(-m.pi)                                          # base transform due to UR standard
)

def FK(q, verbose=False):
    """
    Forward Kinematics function to calculate the position and orientation
    of the end effector given joint angles.

    Parameters:
    q: Joint angles.

    Returns:
    list: Position and orientation of the end effector.
    """
    # Compute the forward kinematics
    T = robot.fkine(q)
    return T

def q2action(current_q: np.array, next_q: np.array, dt: float = 1):
    current_TCP: sm.SE3 = FK(current_q[:-1])
    next_TCP: sm.SE3 = FK(next_q[:-1])

    # current_tcp_T_next_tcp = current_tcp_T_base @ base_T_next_tcp
    current_tcp_T_next_tcp: sm.SE3 = current_TCP.inv() * next_TCP

    angvel_vector = current_tcp_T_next_tcp.eulervec() / dt

    # R_B_TCP = current_TCP.R  # Rotation from base to TCP
    V_TCP_M = current_tcp_T_next_tcp.t / dt #np.transpose(R_B_TCP) @ np.transpose(V_B_M)  # Vector from TCP to Motion

    action = V_TCP_M
    action = np.insert(action, len(action), angvel_vector)  # Insert RPY value at the end
    action = np.insert(action, len(action), next_q[-1])  # Insert Gripper at the end
    return action

def action2T(action: np.array, current_q: np.array, dt: float = 1):
    # current_q = current_q
    vel = action[:3]
    angvel = action[3:6]

    # # Get the current rotation of TCP frame in Base
    T_B_TCP = FK(current_q[:-1])

    cur_tcp_T_next_tcp = sm.SE3.Rt(R=sm.SO3.EulerVec(angvel*dt),t=vel*dt)
    T_B_TCP_next = T_B_TCP * cur_tcp_T_next_tcp

    # RASMUS' METHOD
    base_t_tcp: sm.SE3 = T_B_TCP_next
    base_R_tcp_rest = sm.SO3.EulerVec((0, np.pi, 0))
    tcp_rest_R_tcp = base_R_tcp_rest.inv() * sm.SO3(base_t_tcp)
    tcp_rest_ev_tcp = tcp_rest_R_tcp.eulervec()
    tcp_rest_R_tcp = sm.SO3.EulerVec(tcp_rest_ev_tcp * (0, 0, 1))
    base_R_tcp = base_R_tcp_rest * tcp_rest_R_tcp
    base_t_tcp = sm.SE3.Rt(R=base_R_tcp, t=base_t_tcp.t)

    gripper = action[-1]  # Gripper Value is the last value
    gripper *= 255  # Gripper Value is normalized to 0-1 but should be 0-255
    # if gripper >= 255/4:
    #     gripper = 255
    # else:
    #     gripper = 0
    gripper = [gripper, gripper, gripper] # Format for gripper controller

    # return base_t_tcp, gripper #T_B_TCP_next, gripper #
    return T_B_TCP_next, gripper #