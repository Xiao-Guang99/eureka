@torch.jit.script
def compute_reward(object_pos: torch.Tensor, goal_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Reward function for ShadowHand object rotation task.
    - Encourages bringing the object to the goal position (translation alignment)
    - Uses a Gaussian-shaped shaping term to provide dense reward as the object approaches the goal
    - Provides a small bonus when the object is very close (at_goal)
    """
    # Position delta and distance
    diff = object_pos - goal_pos
    dist = torch.norm(diff, dim=-1)

    # Gaussian-shaped translation reward (higher when closer)
    temp_dist = 0.2
    r_pos = torch.exp(- (dist * dist) / (2.0 * temp_dist * temp_dist))

    # Bonus for being very close to the goal
    goal_thresh = 0.05
    at_goal = dist <= goal_thresh
    at_goal_f = at_goal.to(object_pos.dtype)
    bonus = at_goal_f * 0.25

    # Total reward
    reward = r_pos + bonus

    rewards = {
        "translation": r_pos,
        "at_goal": at_goal_f,
        "bonus": bonus
    }

    return reward, rewards
