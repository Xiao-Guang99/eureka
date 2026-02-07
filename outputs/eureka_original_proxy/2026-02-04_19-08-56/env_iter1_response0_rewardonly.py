@torch.jit.script
def compute_reward(root_states: torch.Tensor, targets: torch.Tensor, dt: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Extract the torso velocity and position
    velocity = root_states[:, 7:10]  # Shape: (N, 3), N is the number of ants
    torso_position = root_states[:, 0:3]  # Shape: (N, 3)
    
    # Forward velocity (x-component)
    forward_velocity = velocity[:, 0]  # Shape: (N, )
    
    # Compute the distance to the target (z-component set to zero)
    to_target = targets - torso_position
    distance_to_target = torch.norm(to_target, p=2, dim=-1)  # Shape: (N, )
    
    # Reward components
    reward_forward_velocity = forward_velocity  # Reward is directly scaled to velocity
    reward_proximity_to_target = -1.0 / (distance_to_target + 1e-5)  # Reward inversely proportional to distance

    # Introduce temperature variables for normalization
    temp_velocity = 0.1
    temp_proximity = 1.0

    # Transform rewards for normalization
    transformed_reward_forward_velocity = torch.exp(reward_forward_velocity / temp_velocity)
    transformed_reward_proximity_to_target = torch.exp(reward_proximity_to_target / temp_proximity)

    # Total reward
    total_reward = transformed_reward_forward_velocity + transformed_reward_proximity_to_target

    # Create a dictionary for individual reward components
    reward_components = {
        'forward_velocity_reward': transformed_reward_forward_velocity,
        'proximity_to_target_reward': transformed_reward_proximity_to_target
    }
    
    return total_reward, reward_components
