@torch.jit.script
def compute_reward(object_rot: torch.Tensor, goal_rot: torch.Tensor, object_angvel: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Improved reward function for spinning the object to a target orientation.

    Inputs (all tensors live on the same device as the inputs):
    - object_rot: Quaternion of the object's current orientation, shape [N, 4]
    - goal_rot: Quaternion of the target orientation, shape [N, 4]
    - object_angvel: Object angular velocity, shape [N, 3]

    Returns:
    - reward: Scalar reward per environment, shape [N] broadcastable to [N]
    - components: dict with detailed reward components
    """

    # Normalize-friendly dot product between current and goal orientations
    dot = torch.sum(object_rot * goal_rot, dim=-1)
    dot = torch.clamp(torch.abs(dot), -1.0, 1.0)

    # Relative angular difference (angle in radians in [0, pi])
    angle = 2.0 * torch.acos(dot)  # [N]

    pi = 3.14159265

    # Component 1: orientation proximity (linear)
    orient_lin = 1.0 - angle / pi
    orient_lin = torch.clamp(orient_lin, 0.0, 1.0)

    # Component 2: orientation proximity (exponential)
    T_orient = 0.8  # internal temperature for orientation shaping
    orient_exp = torch.exp(-angle / T_orient)

    # Weighted orientation reward (scaled to roughly [0,1])
    orient_reward = 0.65 * orient_lin + 0.35 * orient_exp

    # Component 3: spin encouragement based on angular velocity
    angvel_mag = torch.norm(object_angvel, dim=-1)  # [N]
    T_spin = 0.6  # internal temperature for spin shaping
    spin_bonus = 0.25 * (1.0 - torch.exp(-angvel_mag / T_spin))  # [N], max ~0.25

    # Total reward (cap to [0,1] for stability)
    reward = orient_reward + spin_bonus
    reward = torch.clamp(reward, 0.0, 1.0)

    components = {
        "angle_rad": angle,
        "orient_lin": orient_lin,
        "orient_exp": orient_exp,
        "spin_bonus": spin_bonus
    }

    return reward, components
