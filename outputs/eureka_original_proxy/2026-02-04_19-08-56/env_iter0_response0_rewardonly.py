@torch.jit.script
def compute_reward(torso_position: torch.Tensor, torso_velocity: torch.Tensor, goal_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Reward for moving forward
    forward_direction = goal_pos - torso_position
    forward_direction[:, 2] = 0  # Ignore the vertical direction
    forward_direction_norm = torch.norm(forward_direction, p=2, dim=-1)
    
    # Velocity towards the goal
    velocity_reward = torch.sum(torso_velocity * forward_direction / (forward_direction_norm + 1e-5), dim=-1)
    velocity_reward = torch.clamp(velocity_reward, min=0)  # No negative rewards

    # Normalize the rewards
    temp_velocity = 1.0  # Temperature parameter for velocity reward transformation
    transformed_velocity_reward = torch.exp(-temp_velocity * (0.1 - velocity_reward))

    # Calculate total reward
    total_reward = transformed_velocity_reward
    
    # Reward components dictionary
    reward_components = {
        'velocity_reward': transformed_velocity_reward
    }

    return total_reward, reward_components
