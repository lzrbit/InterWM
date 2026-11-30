import os
import glob
import numpy as np
import multiprocessing as mp
from tqdm import tqdm
from commonocean_dc.feasibility.vessel_dynamics import VesselDynamics
import commonocean_dc.feasibility.feasibility_checker as feasibility_checker
from commonocean.scenario.trajectory import Trajectory
from commonocean.scenario.state import GeneralState
from commonocean.common.solution import VesselType
from utils.vehicle_parameters import parameters_vehicle_ddm, set_parameters


# Max allowed self-reconstruction position error (m) for a trajectory to be kept.
threshold = 1.0
orig_dir = './data/waymo_processed_step_1'        # input: step-1 output
processed_dir = './data/waymo_processed_step_2'   # output: adds reconstructed ego control


os.makedirs(processed_dir, exist_ok=True)
files_pattern = os.path.join(orig_dir, '*')
all_files = glob.glob(files_pattern)
filtered_files = [file for file in all_files if not os.path.basename(file).startswith('u_ego')]
recons_error_list = mp.Manager().list()
self_recons_error_list = mp.Manager().list()
sim_fail_num = mp.Value('i', 0)

def process_file(file):
    try:
        data = np.load(file, allow_pickle=True)
        data_dict = {key: data[key] for key in data}
        ego = data_dict['ego']
        gt_future_states = data_dict['gt_future_states']
        ego_gt_traj = gt_future_states[0, :, :5]  # ego ground truth future  x  y
        ego_current_state = ego[-1, :5]  # x y heading  vx vy

        dt = 0.1
        time_step = 0

        vessel = VesselDynamics.YP(VesselType.Vessel1)  # vehicle dynamic model
        set_parameters(vessel, parameters_vehicle_ddm())  # change vehcle parameter from ship to car

        initial_state = GeneralState(position=ego_current_state[:2],
                                     velocity=np.hypot(ego_current_state[3], ego_current_state[4]),
                                     orientation=ego_current_state[2],
                                     time_step=0)

        states = [vessel.convert_initial_state(initial_state)]
        inputs = []
        success = True
        for i in range(50):
            time_step += 1
            next_state = GeneralState(position=ego_gt_traj[i, :2],
                                      velocity=np.hypot(ego_gt_traj[i, 3], ego_gt_traj[i, 4]),
                                      orientation=ego_gt_traj[i, 2],
                                      time_step=time_step)
            states.append(next_state)
        trajectory = Trajectory(initial_time_step=0, state_list=states)

        feasible, reconstructed_inputs = feasibility_checker.trajectory_feasibility(trajectory, vessel, dt)

        if not feasible:
            with sim_fail_num.get_lock():
                sim_fail_num.value += 1
            return

        trajectory_self_reconstructed = [[ego_current_state[0], ego_current_state[1],
                                          np.hypot(ego_current_state[3], ego_current_state[4]),
                                          ego_current_state[2]]]
        for action in reconstructed_inputs.state_list:
            acc = action.acceleration
            yaw_rate = action.yaw_rate
            last_state = trajectory_self_reconstructed[-1]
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
            with sim_fail_num.get_lock():
                sim_fail_num.value += 1
            return

        self_recons_error_list.append(self_recons_error)
        ego_control_acceleration = np.array([u.acceleration for u in reconstructed_inputs.state_list])
        ego_control_yaw_rate = np.array([u.yaw_rate for u in reconstructed_inputs.state_list])
        data_dict.pop('ego_gt_control', None)
        data_dict['ego_control_acceleration'] = ego_control_acceleration
        data_dict['ego_control_yaw_rate'] = ego_control_yaw_rate

        base_filename = os.path.basename(file)
        new_filename = 'u_ego_' + base_filename
        new_file_path = os.path.join(processed_dir, new_filename)
        np.savez(new_file_path, **data_dict)

    except Exception as e:
        print(f"Error processing file {file}: {e}")

if __name__ == "__main__":
    with mp.Pool(16) as pool:
        list(tqdm(pool.imap(process_file, filtered_files), total=len(filtered_files), desc="Processing ego future control"))

    mean_self_recons_error = sum(self_recons_error_list) / len(self_recons_error_list) if self_recons_error_list else 0
    print("Mean Self-Reconstruction Error:", mean_self_recons_error)
    print("Number of simulation failures:", sim_fail_num.value)
 