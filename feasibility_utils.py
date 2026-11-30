import numpy as np
import commonocean_dc.feasibility.feasibility_checker as feasibility_checker
from commonocean_dc.feasibility.vessel_dynamics import VesselDynamics
from commonocean.scenario.trajectory import Trajectory
from commonocean.scenario.state import GeneralState
from commonocean.common.solution import VesselType
from utils.vehicle_parameters import parameters_vehicle_ddm, set_parameters

# Max allowed self-reconstruction position error (m).
threshold = 1.0
self_recons_error_list = []


def reconstruct_ego_control(ego_, gt_future_states_):
    """Recover the ego acceleration / yaw-rate sequence that reproduces the ego
    ground-truth trajectory, using the CommonOcean feasibility checker with the
    vessel dynamics re-parameterised as a vehicle.

    Returns (acceleration, yaw_rate, feasible).
    """
    ego = ego_.squeeze().cpu().numpy()
    gt_future_states = gt_future_states_.squeeze().cpu().numpy()

    ego_gt_traj = gt_future_states[0, :, :5]   # ego future: x, y, heading, vx, vy
    ego_current_state = ego[-1, :5]            # x, y, heading, vx, vy

    dt = 0.1
    vessel = VesselDynamics.YP(VesselType.Vessel1)
    set_parameters(vessel, parameters_vehicle_ddm())  # switch parameters from ship to car

    initial_state = GeneralState(position=ego_current_state[:2],
                                 velocity=np.hypot(ego_current_state[3], ego_current_state[4]),
                                 orientation=ego_current_state[2],
                                 time_step=0)

    # build the reference trajectory (current state + 50 future states)
    states = [vessel.convert_initial_state(initial_state)]
    time_step = 0
    for i in range(50):
        time_step += 1
        next_state = GeneralState(position=ego_gt_traj[i, :2],
                                  velocity=np.hypot(ego_gt_traj[i, 3], ego_gt_traj[i, 4]),
                                  orientation=ego_gt_traj[i, 2],
                                  time_step=time_step)
        states.append(next_state)
    trajectory = Trajectory(initial_time_step=0, state_list=states)

    # check feasibility of the trajectory and recover the input sequence
    feasible, reconstructed_inputs = feasibility_checker.trajectory_feasibility(trajectory, vessel, dt)

    ego_control_acceleration = []
    ego_control_yaw_rate = []
    if not feasible:
        print('State transition feasible? {}'.format(feasible))
        return ego_control_acceleration, ego_control_yaw_rate, feasible

    # forward-integrate the recovered inputs and measure the reconstruction error
    trajectory_self_reconstructed = [[ego_current_state[0], ego_current_state[1],
                                      np.hypot(ego_current_state[3], ego_current_state[4]), ego_current_state[2]]]
    for action in reconstructed_inputs.state_list:
        acc = action.acceleration
        yaw_rate = action.yaw_rate
        last_state = trajectory_self_reconstructed[-1]  # [x, y, v, heading]
        new_x = last_state[0] + dt * last_state[2] * np.cos(last_state[3])
        new_y = last_state[1] + dt * last_state[2] * np.sin(last_state[3])
        new_yaw = last_state[3] + dt * yaw_rate
        new_v = last_state[2] + dt * acc
        trajectory_self_reconstructed.append([new_x, new_y, new_v, new_yaw])

    orig_pos = np.array([x.position for x in trajectory.state_list])
    self_recon_pos = np.array([state[0:2] for state in trajectory_self_reconstructed])

    self_recons_diff = orig_pos - self_recon_pos
    self_recons_error = np.mean(np.sqrt(np.sum(self_recons_diff ** 2, axis=1)))

    if self_recons_error > threshold:
        print('The position error is larger than {}'.format(threshold))

    self_recons_error_list.append(self_recons_error)
    ego_control_acceleration = np.array([u.acceleration for u in reconstructed_inputs.state_list])
    ego_control_yaw_rate = np.array([u.yaw_rate for u in reconstructed_inputs.state_list])

    return ego_control_acceleration, ego_control_yaw_rate, feasible
