@torch.jit.script
def compute_reward(torso_position: torch.Tensor, torso_velocity: torch.Tensor, target_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Define a temperature parameter for normalization
    temperature = 0.1

    # Reward for moving toward the target position
    forward_direction = target_pos - torso_position
    forward_direction[:, 2] = 0.0  # Ignore vertical component
    distance_to_target = torch.norm(forward_direction, p=2, dim=-1)

    # Reward for speed (magnitude of torso velocity)
    speed_reward = torch.norm(torso_velocity, p=2, dim=1)

    # Combine both rewards
    total_reward = -distance_to_target + speed_reward

    # Normalize the total reward with an exponential function
    total_reward_normalized = torch.exp(total_reward / temperature)

    # Create individual reward components for logging or analysis
    reward_components = {
        'distance_to_target': distance_to_target,
        'speed_reward': speed_reward,
    }

    return total_reward_normalized, reward_components
