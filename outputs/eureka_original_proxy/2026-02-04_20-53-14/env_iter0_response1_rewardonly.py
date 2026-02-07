@torch.jit.script
def compute_reward(object_pos: torch.Tensor,
                   object_rot: torch.Tensor,
                   goal_pos: torch.Tensor,
                   goal_rot: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

    # Normalize object and goal orientations (quaternions)
    o_norm = torch.norm(object_rot, dim=1, keepdim=True)
    g_norm = torch.norm(goal_rot, dim=1, keepdim=True)
    # Avoid division by zero
    o_norm = torch.clamp(o_norm, min=1e-8)
    g_norm = torch.clamp(g_norm, min=1e-8)

    q_obj = object_rot / o_norm
    q_goal = goal_rot / g_norm

    # Orientation error using the absolute dot product of unit quaternions
    dot = torch.sum(q_obj * q_goal, dim=1)
    dot = torch.abs(dot)
    dot = torch.clamp(dot, -1.0, 1.0)
    orient_error = 1.0 - dot  # smaller is better

    # Position error
    pos_diff = object_pos - goal_pos
    pos_error = torch.sqrt((pos_diff * pos_diff).sum(dim=1) + 1e-8)

    # Transformation parameters (not inputs)
    pos_temp = 0.4
    ori_temp = 0.4

    # Transformed (bounded) reward components
    r_pos = torch.exp(-pos_error / pos_temp)
    r_ori = torch.exp(-orient_error / ori_temp)

    # Total reward (sum of components)
    total_reward = r_pos + r_ori

    # Bonus when both pose and orientation are very close
    close_mask = (pos_error < 0.05) & (orient_error < 0.05)
    bonus = close_mask.to(object_pos.dtype)
    total_reward = total_reward + bonus

    # Pack individual reward components
    components = {
        "pos_reward": r_pos,
        "ori_reward": r_ori,
        "bonus": bonus
    }

    return total_reward, components
