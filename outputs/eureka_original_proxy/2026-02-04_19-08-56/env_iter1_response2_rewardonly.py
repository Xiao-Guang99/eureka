@torch.jit.script
def compute_reward(root_states: torch.Tensor, targets: torch.Tensor, dt: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Extract the torso position and velocity
    torso_position = root_states[:, 0:3]  # Shape: (N, 3)
    velocity = root_states[:, 7:10]  # Shape: (N, 3)

    # Calculate forward velocity (x-component)
    forward_velocity = velocity[:, 0]  # Shape: (N,)

    # Calculate progress towards the target in the x-direction
    to_target = targets - torso_position  # Shape: (N, 3)
    direction_to_target = to_target[:, 0]  # x-component towards the target

    # Reward components
    reward_forward_velocity = torch.mean(forward_velocity) * 1.5  # Increased impact
    progress_reward = torch.mean(torch.clamp(direction_to_target, min=0.0))  # Only reward if moving towards the target

    # Introduce temperature variables for normalization
    temp_velocity = 1.0
    temp_progress = 1.0

    # Transform rewards for normalization
    transformed_reward_forward_velocity = torch.exp(reward_forward_velocity / temp_velocity)
    transformed_progress_reward = torch.exp(progress_reward / temp_progress)

    # Total reward
    total_reward = transformed_reward_forward_velocity + transformed_progress_reward

    # Create a dictionary for individual reward components
    reward_components = {
        'forward_velocity_reward': transformed_reward_forward_velocity,
        'progress_reward': transformed_progress_reward
    }
    
    return total_reward, reward_components
