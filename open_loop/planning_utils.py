import torch
from torch.nn import functional as F


def bicycle_model(control, current_state, max_delta=0.6, use_tan=False):
    """Rolls out a kinematic bicycle model.

    control:       (B, T, 2) acceleration [m/s^2] and steering angle [rad]
    current_state: (B, >=5) x, y, heading, vx, vy, ...
    Returns (B, T, 4): x, y, heading, speed.

    The heading rate is v * delta / L by default (small-angle approximation,
    used in training and in the planner cost); use_tan=True uses v * tan(delta) / L
    (used in open-loop evaluation).
    """
    dt = 0.1  # [s]
    max_a = 5  # [m/s^2]
    L = 3.089  # wheelbase [m]

    x_0 = current_state[:, 0]
    y_0 = current_state[:, 1]
    theta_0 = current_state[:, 2]
    v_0 = torch.hypot(current_state[:, 3], current_state[:, 4])
    a = control[:, :, 0].clamp(-max_a, max_a)
    delta = control[:, :, 1].clamp(-max_delta, max_delta)

    # speed
    v = v_0.unsqueeze(1) + torch.cumsum(a * dt, dim=1)
    v = torch.clamp(v, min=0)

    # heading
    if use_tan:
        d_theta = v * torch.tan(delta) / L
    else:
        d_theta = v * delta / L
    theta = theta_0.unsqueeze(1) + torch.cumsum(d_theta * dt, dim=-1)
    theta = torch.fmod(theta, 2*torch.pi)

    # position
    x = x_0.unsqueeze(1) + torch.cumsum(v * torch.cos(theta) * dt, dim=-1)
    y = y_0.unsqueeze(1) + torch.cumsum(v * torch.sin(theta) * dt, dim=-1)

    traj = torch.stack([x, y, theta, v], dim=-1)

    return traj


def select_future(plans, predictions, scores=None, best_mode=None):
    """Picks one joint mode per sample.

    plans: (B, 3, ...), predictions: (B, 3, ...). The mode is best_mode if given
    (e.g. the oracle mode from mfma_loss), otherwise argmax of scores (B, 3).
    """
    if best_mode is None:
        best_mode = torch.argmax(scores, dim=-1)
    plan = torch.stack([plans[i, m] for i, m in enumerate(best_mode)])
    prediction = torch.stack([predictions[i, m] for i, m in enumerate(best_mode)])

    return plan, prediction


def mfma_loss(plans, predictions, scores, ground_truth, weights):
    """Multi-future multi-agent loss.

    plans:        (B, 3, T, 3) ego trajectories from the decoded controls
    predictions:  (B, 3, N, T, 3)
    scores:       (B, 3)
    ground_truth: (B, N+1, T, >=2), index 0 is the ego
    weights:      (B, N, T, 3) validity mask of the neighbours
    Returns the loss and the selected (oracle) mode (B,).

    The mode is selected on the joint ego + neighbour error at 1 s intervals;
    the regression term covers the neighbours only (the ego is supervised
    through the planner output).
    """
    predictions = predictions * weights.unsqueeze(1)
    prediction_distance = torch.norm(predictions[:, :, :, 9::10, :2] - ground_truth[:, None, 1:, 9::10, :2], dim=-1)
    plan_distance = torch.norm(plans[:, :, 9::10, :2] - ground_truth[:, None, 0, 9::10, :2], dim=-1)
    prediction_distance = prediction_distance.mean(-1).sum(-1)
    plan_distance = plan_distance.mean(-1)

    best_mode = torch.argmin(plan_distance+prediction_distance, dim=-1)
    score_loss = F.cross_entropy(scores, best_mode)
    best_mode_plan = torch.stack([plans[i, m] for i, m in enumerate(best_mode)])
    best_mode_prediction = torch.stack([predictions[i, m] for i, m in enumerate(best_mode)])
    prediction = torch.cat([best_mode_plan.unsqueeze(1), best_mode_prediction], dim=1)

    prediction_loss = 0
    for i in range(1, prediction.shape[1]):
        prediction_loss += F.l1_loss(prediction[:, i, :, :2], ground_truth[:, i, :, :2])
        prediction_loss += F.l1_loss(prediction[:, i, -1, :2], ground_truth[:, i, -1, :2])

    return 0.5 * prediction_loss + score_loss, best_mode


def planning_metrics(plan_trajectory, prediction_trajectories, ground_truth_trajectories, weights):
    """Planner and predictor ADE / FDE.

    plan_trajectory: (B, T, >=2), prediction_trajectories: (B, N, T, >=2),
    ground_truth_trajectories: (B, N+1, T, >=2), weights: (B, N, T, 3).
    """
    prediction_trajectories = prediction_trajectories * weights
    plan_distance = torch.norm(plan_trajectory[:, :, :2] - ground_truth_trajectories[:, 0, :, :2], dim=-1)
    prediction_distance = torch.norm(prediction_trajectories[:, :, :, :2] - ground_truth_trajectories[:, 1:, :, :2], dim=-1)

    # planning
    plannerADE = torch.mean(plan_distance)
    plannerFDE = torch.mean(plan_distance[:, -1])

    # prediction
    predictorADE = torch.mean(prediction_distance, dim=-1)
    predictorADE = torch.masked_select(predictorADE, weights[:, :, 0, 0])
    predictorADE = torch.mean(predictorADE)
    predictorFDE = prediction_distance[:, :, -1]
    predictorFDE = torch.masked_select(predictorFDE, weights[:, :, 0, 0])
    predictorFDE = torch.mean(predictorFDE)

    return plannerADE.item(), plannerFDE.item(), predictorADE.item(), predictorFDE.item()


def project_to_frenet_frame(traj, ref_line):
    """(B, T, >=2) Cartesian points -> (B, T, 2) (s, l) along ref_line (B, 1200, >=3).

    The reference line is sampled at 0.1 m with the current position at index 200.
    """
    distance_to_ref = torch.cdist(traj[:, :, :2], ref_line[:, :, :2])
    k = torch.argmin(distance_to_ref, dim=-1).view(-1, traj.shape[1], 1).expand(-1, -1, 3)
    ref_points = torch.gather(ref_line, 1, k)
    x_r, y_r, theta_r = ref_points[:, :, 0], ref_points[:, :, 1], ref_points[:, :, 2]
    x, y = traj[:, :, 0], traj[:, :, 1]
    s = 0.1 * (k[:, :, 0] - 200)
    l = torch.sign((y-y_r)*torch.cos(theta_r)-(x-x_r)*torch.sin(theta_r)) * torch.sqrt(torch.square(x-x_r)+torch.square(y-y_r))
    sl = torch.stack([s, l], dim=-1)

    return sl


def project_to_cartesian_frame(traj, ref_line):
    """(B, T, 2) (s, l) -> (B, T, 2) Cartesian (x, y); inverse of project_to_frenet_frame."""
    k = (10 * traj[:, :, 0] + 200).long()
    k = torch.clip(k, 0, 1200-1)
    ref_points = torch.gather(ref_line, 1, k.view(-1, traj.shape[1], 1).expand(-1, -1, 3))
    x_r, y_r, theta_r = ref_points[:, :, 0], ref_points[:, :, 1], ref_points[:, :, 2]
    x = x_r - traj[:, :, 1] * torch.sin(theta_r)
    y = y_r + traj[:, :, 1] * torch.cos(theta_r)
    xy = torch.stack([x, y], dim=-1)

    return xy
