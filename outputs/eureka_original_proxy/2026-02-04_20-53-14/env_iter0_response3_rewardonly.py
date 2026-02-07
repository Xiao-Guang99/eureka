@torch.jit.script
def compute_reward(object_rot: torch.Tensor,
                   goal_rot: torch.Tensor,
                   object_angvel: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

    # Orientation error between current object rotation and goal rotation
    # Use quaternion dot product to estimate orientation difference
    dot = torch.sum(object_rot * goal_rot, dim=-1)  # shape: [N] or []
    dot = torch.clamp(dot, -1.0, 1.0)
    dot_abs = torch.abs(dot)

    # Handle double-cover quaternion representation by taking absolute value
    angle_error = 2.0 * torch.acos(dot_abs)  # radians, in [0, pi]

    # Orientation reward component (higher when angle_error is small)
    tau_orient = 0.5  # temperature parameter for orientation reward
    R_orient = torch.exp(-tau_orient * angle_error)

    # Velocity penalty to discourage unnecessary fast rotations
    angvel_sq = torch.sum(object_angvel * object_angvel, dim=-1)
    vel_coeff = 0.1  # weight for velocity penalty
    V_penalty = -vel_coeff * angvel_sq

    # Total reward
    reward = R_orient + V_penalty

    info: Dict[str, torch.Tensor] = {
        "angle_error": angle_error,
        "dot_product": dot,
        "R_orient": R_orient,
        "V_penalty": V_penalty
    }

    return reward, info
