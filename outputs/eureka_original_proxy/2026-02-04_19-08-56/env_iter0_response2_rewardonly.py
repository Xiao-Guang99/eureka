@torch.jit.script
def compute_reward(root_states: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Temperature parameters for reward components
    speed_temp: float = 0.1
    action_temp: float = 0.05

    # Extract data from root states
    torso_velocity = root_states[:, 7:10]  # velocity components (vx, vy, vz)
    forward_velocity = torso_velocity[:, 0]  # velocity in the forward direction (x-axis)

    # Calculate speed reward component (running forward)
    speed_reward = forward_velocity  # directly use velocity in reward (assumes max forward velocities are most beneficial)
    
    # Calculate action penalty (encourages smoother actions)
    action_penalty = -torch.norm(action, p=2, dim=-1)  # penalty for high action magnitudes

    # Transform rewards with temperature
    speed_reward_transformed = torch.exp(speed_temp * speed_reward)
    action_penalty_transformed = torch.exp(action_temp * action_penalty)

    # Total reward is speed reward minus action penalty
    total_reward = speed_reward_transformed + action_penalty_transformed

    # Create component rewards dictionary
    reward_components = {
        'speed_reward': speed_reward_transformed,
        'action_penalty': action_penalty_transformed
    }

    return total_reward, reward_components
