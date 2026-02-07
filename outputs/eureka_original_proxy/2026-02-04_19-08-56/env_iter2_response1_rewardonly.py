@torch.jit.script
def compute_reward(root_states: torch.Tensor, prev_root_states: torch.Tensor, dt: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Extract the torso velocity and position
    velocity = root_states[:, 7:10]  # Shape: (N, 3)
    torso_position = root_states[:, 0:3]  # Shape: (N, 3)
    prev_torso_position = prev_root_states[:, 0:3]  # Shape: (N, 3)

    # Calculate the forward velocity (x-component of the velocity)
    forward_velocity = velocity[:, 0]  # Shape: (N, )

    # Reward based on forward speed (encourages moving faster)
    reward_forward_velocity = forward_velocity 

    # Calculate the distance moved from previous position
    distance_moved = torch.norm(torso_position - prev_torso_position, p=2, dim=-1)  # Shape: (N, )
    reward_distance_moved = distance_moved / dt  # Normalize by time to give movement per timestep

    # Compute a task score as a combination of speed and distance moved
    task_score = forward_velocity + reward_distance_moved  # If both components are beneficial

    # Introduce temperature variables for normalization
    temp_forward_velocity = 1.0
    temp_distance_moved = 1.0
    temp_task_score = 1.0

    # Transform rewards for normalization
    transformed_reward_forward_velocity = torch.exp(reward_forward_velocity / temp_forward_velocity).mean()
    transformed_reward_distance_moved = torch.exp(reward_distance_moved / temp_distance_moved).mean()
    transformed_task_score = torch.exp(task_score / temp_task_score).mean()

    # Total reward
    total_reward = transformed_reward_forward_velocity + transformed_reward_distance_moved + transformed_task_score

    # Create a dictionary for individual reward components
    reward_components = {
        'forward_velocity_reward': transformed_reward_forward_velocity,
        'distance_moved_reward': transformed_reward_distance_moved,
        'task_score': transformed_task_score,
    }

    return total_reward, reward_components
