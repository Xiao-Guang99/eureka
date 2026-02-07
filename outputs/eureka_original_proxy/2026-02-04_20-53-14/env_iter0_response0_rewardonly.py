@torch.jit.script
def compute_reward(object_rot: torch.Tensor, goal_rot: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Compute orientation error between current object rotation and target rotation
    # Use absolute dot product to handle quaternion sign ambiguity (q ~ -q)
    dot = torch.sum(object_rot * goal_rot, dim=-1)
    dot = torch.abs(dot)
    dot = torch.clamp(dot, -1.0, 1.0)
    angle = 2.0 * torch.acos(dot)  # angular difference in radians, range [0, pi]

    pi = 3.14159265
    # Linear-style component: reward decreases linearly with angle
    comp_linear = 1.0 - angle / pi
    comp_linear = torch.clamp(comp_linear, 0.0, 1.0)

    # Exponential-style component with internal temperature T1 (not an input)
    T1 = 0.5
    comp_exp = torch.exp(-angle / T1)

    # Combine components into a final reward (scaled to [0,1])
    reward = 0.6 * comp_linear + 0.4 * comp_exp
    reward = torch.clamp(reward, 0.0, 1.0)

    components = {
        "angle_rad": angle,
        "comp_linear": comp_linear,
        "comp_exp": comp_exp
    }

    return reward, components
