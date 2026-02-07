@torch.jit.script
def compute_reward(root_states: torch.Tensor, dt: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Extract the torso velocity
    velocity = root_states[:, 7:10]  # Shape: (N, 3)
    
    # Calculate the forward velocity (x-component of the velocity)
    forward_velocity = velocity[:, 0]  # Shape: (N, )
    
    # Reward based on forward speed (encourages moving faster)
    # Applying scaling to encourage higher rewards
    scaling_factor = 0.5  # Adjust this as necessary
    reward_forward_velocity = scaling_factor * forward_velocity
    
    # Task score: encourage stability and penalize excessive tilt/rotation
    torso_rotation = root_states[:, 3:7]  # Assuming quaternion values
    # Calculate the angle of the torso with respect to an upright position
    angle_from_up = torch.acos(torso_rotation[:, 2])  # Example: using z-component for upright
    stability_penalty = torch.abs(angle_from_up)  # Penalize if tilted
    reward_stability = -stability_penalty.mean()  # Minimize penalty, maximize stability
    
    # Introduce temperature variables for normalization
    temp_velocity = 1.0
    temp_stability = 1.0
    
    # Transform rewards for normalization
    transformed_reward_forward_velocity = torch.exp(reward_forward_velocity / temp_velocity).mean()
    transformed_reward_stability = torch.exp(reward_stability / temp_stability)
    
    # Total reward
    total_reward = transformed_reward_forward_velocity + transformed_reward_stability

    # Create a dictionary for individual reward components
    reward_components = {
        'forward_velocity_reward': transformed_reward_forward_velocity,
        'stability_reward': transformed_reward_stability
    }
    
    return total_reward, reward_components
