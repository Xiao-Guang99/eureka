@torch.jit.script
def compute_reward(object_rot: torch.Tensor, goal_rot: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Improved reward for spinning the object to a target orientation.

    Components:
    - angle_rad: angular difference between current and target orientation (0 => aligned).
    - comp_linear: linear shaping based on angle (higher when closer to target).
    - comp_exp: exponential shaping to provide stronger gradient for large errors.
    - comp_success: differentiable surrogate of reaching a near-goal orientation.

    Total reward is a weighted sum of the components, clipped to [0, 1].
    Temperatures and thresholds are internal constants (not inputs).
    """
    # Compute orientation error using quaternion dot product (handle q ~ -q by using abs(dot))
    dot = (object_rot * goal_rot).sum(dim=-1)
    dot = dot.abs()
    dot = torch.clamp(dot, -1.0, 1.0)
    angle = 2.0 * torch.acos(dot)  # radians, in [0, pi]

    pi = 3.14159265

    # Component 1: linear shaping (0 at pi, 1 at 0)
    comp_linear = 1.0 - angle / pi
    comp_linear = comp_linear.clamp(0.0, 1.0)

    # Component 2: exponential shaping (faster gradient away from zero)
    T_exp = 0.8  # internal temperature for exponential shaping
    comp_exp = torch.exp(-angle / T_exp)

    # Component 3: differentiable success surrogate (sigmoid-like)
    angle_thresh = 0.25  # rad
    eps = 0.1
    comp_success = 1.0 / (1.0 + torch.exp((angle - angle_thresh) / eps))
    comp_success = comp_success.clamp(0.0, 1.0)

    # Weights for each component (tune for better learning)
    w_linear = 0.40
    w_exp = 0.30
    w_success = 0.30

    reward = w_linear * comp_linear + w_exp * comp_exp + w_success * comp_success
    reward = reward.clamp(0.0, 1.0)

    components = {
        "angle_rad": angle,
        "comp_linear": comp_linear,
        "comp_exp": comp_exp,
        "comp_success": comp_success
    }

    return reward, components
