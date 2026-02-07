@torch.jit.script
def compute_reward(root_states: torch.Tensor, dt: float, episode_length: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Extract the torso velocity
    velocity = root_states[:, 7:10]  # Shape: (N, 3)
    
    # Calculate the forward velocity (x-component of the velocity)
    forward_velocity = velocity[:, 0]  # Shape: (N, )
    
    # Reward based on forward speed (encourages moving faster)
    reward_forward_velocity = forward_velocity.mean()  # Average forward speed
    
    # Introduce reward for longer episode length
    reward_episode_length = episode_length / 1000.0  # Normalize to a reasonable range
    
    # Introduce task score, assuming it's computed elsewhere; using placeholder for analysis
    reward_task_score = torch.tensor(0.05)  # Placeholder for the actual task score
    
    # Introduce temperature parameters for normalization
    temp_velocity = 1.0
    temp_episode_length = 1.0
    temp_task_score = 1.0
    
    # Transform rewards for normalization
    transformed_reward_forward_velocity = torch.exp(reward_forward_velocity / temp_velocity)
    transformed_reward_episode_length = torch.exp(reward_episode_length / temp_episode_length)
    transformed_reward_task_score = torch.exp(reward_task_score / temp_task_score)
    
    # Total reward
    total_reward = transformed_reward_forward_velocity + transformed_reward_episode_length + transformed_reward_task_score

    # Create a dictionary for individual reward components
    reward_components = {
        'forward_velocity_reward': transformed_reward_forward_velocity,
        'episode_length_reward': transformed_reward_episode_length,
        'task_score_reward': transformed_reward_task_score
    }
    
    return total_reward, reward_components
