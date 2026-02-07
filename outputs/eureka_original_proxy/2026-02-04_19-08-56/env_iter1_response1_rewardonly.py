@torch.jit.script
def compute_reward(root_states: torch.Tensor, dt: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Extract the torso velocity
    velocity = root_states[:, 7:10]  # Shape: (N, 3)
    
    # Calculate the forward velocity (x-component of the velocity)
    forward_velocity = velocity[:, 0]  # Shape: (N, )
    
    # Reward based on forward speed (encourages moving faster)
    reward_forward_velocity = forward_velocity  # Use raw value to allow variations
    
    # Reward for distance traveled in the last timestep
    distance_moved = forward_velocity * dt  # Use velocity * time to get distance
    reward_distance_moved = distance_moved.mean()  # Average distance moved over batch
    
    # Introduce temperature variables for normalization
    temp_velocity = 1.0
    
    # Transform rewards for normalization
    transformed_reward_forward_velocity = torch.exp(reward_forward_velocity / temp_velocity).mean()
    transformed_reward_distance_moved = torch.exp(reward_distance_moved / temp_velocity)
    
    # Total reward
    total_reward = transformed_reward_forward_velocity + transformed_reward_distance_moved

    # Create a dictionary for individual reward components
    reward_components = {
        'forward_velocity_reward': transformed_reward_forward_velocity,
        'distance_moved_reward': transformed_reward_distance_moved
    }
    
    return total_reward, reward_components
