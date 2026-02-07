@torch.jit.script
def compute_reward(object_rot: torch.Tensor, goal_rot: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Compute angular difference between current object rotation and target rotation
    dot = torch.sum(object_rot * goal_rot, dim=-1)  # shape: [N]
    dot = torch.clamp(dot, -1.0, 1.0)
    dot = torch.abs(dot)
    angle = 2.0 * torch.acos(dot)  # in radians, range [0, pi]

    # Internal temperatures / scales (not inputs)
    sigma = 0.8
    T_exp = 0.9
    p_linear = 1.5

    # Component 1: Gaussian-like similarity (gives strong reward when angle ~ 0)
    comp_gauss = torch.exp(- (angle * angle) / (2.0 * sigma * sigma))

    # Component 2: Adjusted linear progress in orientation space (accentuates progress)
    comp_linear = 1.0 - (angle / 3.14159265) ** p_linear
    comp_linear = torch.clamp(comp_linear, 0.0, 1.0)

    # Component 3: Gentle smoothing term
    comp_exp = torch.exp(-angle / T_exp)

    # Combine components into a base reward
    reward = 0.65 * comp_gauss + 0.25 * comp_linear + 0.10 * comp_exp
    reward = torch.clamp(reward, 0.0, 1.0)

    # Small per-step success bonus when orientation is very close
    success_bonus = (angle < 0.15).float() * 0.5  # shape: [N]
    reward = reward + success_bonus
    reward = torch.clamp(reward, 0.0, 1.0)

    components = {
        "angle_rad": angle,
        "comp_gauss": comp_gauss,
        "comp_linear": comp_linear,
        "comp_exp": comp_exp,
        "success_bonus": success_bonus
    }

    return reward, components
