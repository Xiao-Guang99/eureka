@torch.jit.script
def compute_reward(object_rot: torch.Tensor, goal_rot: torch.Tensor, object_angvel: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

    # Orientation distance between current object rotation and target rotation
    dot = torch.sum(object_rot * goal_rot, dim=-1)
    dot = torch.abs(dot)
    dot = torch.clamp(dot, -1.0, 1.0)
    angle = 2.0 * torch.acos(dot)  # radians, range [0, pi]

    pi = 3.141592653589793

    # Component 1: orientation similarity (1.0 when aligned, shaped for learning)
    comp_orient = 1.0 - angle / pi
    comp_orient = torch.clamp(comp_orient, 0.0, 1.0)

    # Component 2: dense shaping for faster credit when closer to target
    T_orient = 0.8
    comp_exp = torch.exp(-angle / T_orient)

    # Component 3: reward for slow angular motion (encourage smooth approach)
    angvel = torch.norm(object_angvel, dim=-1)
    T_angvel = 0.5
    comp_angvel = torch.exp(-angvel / T_angvel)

    # Combine components with balanced weights
    reward = 0.52 * comp_orient + 0.28 * comp_exp + 0.18 * comp_angvel

    # Bonus when orientation is effectively reached
    threshold = 0.2  # radians
    bonus = torch.where(angle < threshold,
                        torch.tensor(0.15, dtype=angle.dtype, device=angle.device),
                        torch.tensor(0.0, dtype=angle.dtype, device=angle.device))
    reward = reward + bonus
    reward = torch.clamp(reward, 0.0, 1.0)

    components = {
        "angle_rad": angle,
        "comp_orient": comp_orient,
        "comp_exp": comp_exp,
        "comp_angvel": comp_angvel,
        "bonus": bonus
    }

    return reward, components
