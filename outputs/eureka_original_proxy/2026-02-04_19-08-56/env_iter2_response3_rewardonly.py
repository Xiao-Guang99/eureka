@torch.jit.script
def compute_reward(root_states: torch.Tensor, dt: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Extract the torso velocity
    velocity = root_states[:, 7:10]  # Shape: (N, 3)
    
    # Calculate forward velocity (x-component of the velocity)
    forward_velocity = velocity[:, 0]  # Shape: (N, )
    
    # Reward based on forward speed (encourages moving faster)
    # Introduce a scaling factor to amplify learning
    scaling_factor = 5.0
    reward_forward_velocity = forward_velocity * scaling_factor
    
    # Redefine task score based on velocity and forward movement
    task_success_rate = torch.mean(forward_velocity) / (torch.norm(velocity, p=2, dim=-1) + 1e-6)  # Adding a small constant to avoid division by zero
    
    # Transform rewards for normalization
    temp_velocity = 0.5
    temp_task_score = 1.0
    
    transformed_reward_forward_velocity = torch.exp(reward_forward_velocity / temp_velocity).mean()
    transformed_task_score = torch.exp(task_success_rate / temp_task_score)

    # Total reward
    total_reward = transformed_reward_forward_velocity + transformed_task_score

    # Create a dictionary for individual reward components
    reward_components = {
        'forward_velocity_reward': transformed_reward_forward_velocity,
        'task_score': transformed_task_score
    }
    
    return total_reward, reward_components
