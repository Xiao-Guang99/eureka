@torch.jit.script
def compute_reward(root_states: torch.Tensor, targets: torch.Tensor, dt: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Extract the torso velocity
    velocity = root_states[:, 7:10]  # Shape: (N, 3), N is the number of ants
    
    # Calculate the forward velocity (x-component of the velocity)
    forward_velocity = velocity[:, 0]  # Shape: (N, )
    
    # Compute the distance to the target (assumes target is directly in front)
    torso_position = root_states[:, 0:3]  # Shape: (N, 3)
    to_target = (targets - torso_position)[:, 0]  # Shape: (N, )
    
    # Scale for new reward components
    distance_to_target = torch.clamp(torch.norm(to_target, p=2), min=1.0)  # Ensure no division by zero
    speed_penalty = -torch.log(distance_to_target) / dt  # Reward for being closer to the target (less distance is better)
    
    # Reward components
    reward_forward_velocity = torch.mean(forward_velocity**2)  # Square the forward velocity for more pronounced reward
    reward_proximity_to_target = speed_penalty  # Non-zero values for being close
    
    # Introduce temperature variables for normalization
    temp_velocity = 1.0
    temp_proximity = 0.5  # Adjusted to create more impactful feedback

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
