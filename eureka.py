import hydra
import numpy as np 
import json
import logging 
import matplotlib.pyplot as plt
import os
import openai
import re
import subprocess
from pathlib import Path
import shutil
import time 
import itertools # <--- 新增：用于全排列 A(4,4)
import textwrap  # <--- 新增：用于处理代码缩进

from utils.misc import * 
from utils.file_utils import find_files_with_substring, load_tensorboard_logs
from utils.create_task import create_task
from utils.extract_task_code import *

EUREKA_ROOT_DIR = os.getcwd()
ISAAC_ROOT_DIR = f"{EUREKA_ROOT_DIR}/../isaacgymenvs/isaacgymenvs"

# =========================================================
#  辅助函数 1: 代码清洗工 (标准化 GPT 输出)
# =========================================================
def process_code_string(raw_text):
    import re
    import textwrap
    
    # 1. 提取 markdown 代码块
    pattern = r'```python(.*?)```'
    match = re.search(pattern, raw_text, re.DOTALL)
    if match:
        code = match.group(1)
    else:
        code = raw_text
        
    # 2. 修复缩进和首尾空白
    code = code.strip()
    code = textwrap.dedent(code)
    
    # 3. 简单检查
    if "def compute_reward" not in code:
        return None
        
    # 4. 强制添加 Isaac Gym 需要的标准头 (防止 import 丢失)
    header = """
from typing import Tuple, Dict
import math
import torch
from torch import Tensor
@torch.jit.script
"""
    # 移除原代码中可能重复的 import
    lines = code.split('\n')
    cleaned_lines = []
    for l in lines:
        if l.strip().startswith('import') or l.strip().startswith('from'):
            continue
        cleaned_lines.append(l)
    
    # 重新组合
    final_code = header + "\n".join(cleaned_lines)
    return final_code

# =========================================================
#  辅助函数 2: 1-Step 质检员 (Dry Run Validator)
# =========================================================
def validate_reward_code(code_string, task_name, suffix, isaac_root, iter_num, sample_id, attempt_id):
    """
    保存代码并运行 1 个 step。
    返回: (True/False, 日志路径)
    """
    # 构造临时文件名，方便追踪
    temp_logname = f"validate_iter{iter_num}_sample{sample_id}_try{attempt_id}.log"
    # 目标文件路径 (Isaac Gym 读取的位置)
    output_file = f"{isaac_root}/tasks/{task_name.lower()}{suffix.lower()}.py"
    
    # 1. 写入代码
    try:
        with open(output_file, 'w') as file:
            file.write(code_string)
    except Exception as e:
        return False, f"Write Error: {e}"
        
    # 2. 构造“只跑1步”的命令
    cmd = [
        'python', '-u', f'{isaac_root}/train.py',  
        'hydra/output=subprocess',
        f'task={task_name}{suffix}', 
        'headless=True',  # 不显示画面
        'force_render=False',
        'max_iterations=1' # <--- 核心：只跑1步，快速验证
    ]
    
    # 3. 执行验证
    logging.info(f"    [Validator] Testing code (Iter{iter_num}-S{sample_id}-Try{attempt_id})...")
    with open(temp_logname, 'w') as f:
        try:
            # timeout=60秒，防止死锁
            subprocess.run(cmd, stdout=f, stderr=f, timeout=60, check=True)
            return True, temp_logname
        except subprocess.CalledProcessError:
            return False, temp_logname # 运行报错 (Exit Code != 0)
        except subprocess.TimeoutExpired:
            return False, temp_logname # 超时
        
@hydra.main(config_path="cfg", config_name="config", version_base="1.1")
def main(cfg):
    workspace_dir = Path.cwd()
    logging.info(f"Workspace: {workspace_dir}")
    logging.info(f"Project Root: {EUREKA_ROOT_DIR}")

    openai.api_key = os.getenv("OPENAI_API_KEY")
    openai.api_base = "https://api.openai-hk.com/v1"

    task = cfg.env.task
    task_description = cfg.env.description
    suffix = cfg.suffix
    model = cfg.model
    logging.info(f"Using LLM: {model}")
    logging.info("Task: " + task)
    logging.info("Task description: " + task_description)

    env_name = cfg.env.env_name.lower()
    env_parent = 'isaac' if f'{env_name}.py' in os.listdir(f'{EUREKA_ROOT_DIR}/envs/isaac') else 'dexterity'
    task_file = f'{EUREKA_ROOT_DIR}/envs/{env_parent}/{env_name}.py'
    task_obs_file = f'{EUREKA_ROOT_DIR}/envs/{env_parent}/{env_name}_obs.py'
    shutil.copy(task_obs_file, f"env_init_obs.py")
    task_code_string  = file_to_string(task_file)
    task_obs_code_string  = file_to_string(task_obs_file)
    output_file = f"{ISAAC_ROOT_DIR}/tasks/{env_name}{suffix.lower()}.py"

    # Loading all text prompts
    prompt_dir = f'{EUREKA_ROOT_DIR}/utils/prompts'
    initial_system = file_to_string(f'{prompt_dir}/initial_system.txt')
    code_output_tip = file_to_string(f'{prompt_dir}/code_output_tip.txt')
    code_feedback = file_to_string(f'{prompt_dir}/code_feedback.txt')
    initial_user = file_to_string(f'{prompt_dir}/initial_user.txt')
    reward_signature = file_to_string(f'{prompt_dir}/reward_signature.txt')
    policy_feedback = file_to_string(f'{prompt_dir}/policy_feedback.txt')
    execution_error_feedback = file_to_string(f'{prompt_dir}/execution_error_feedback.txt')

    # --- 新增：加载四角色 System Prompt ---
    # 注意：这里使用 format 将技术约束注入到 prompt 中
    generator_system = file_to_string(f'{prompt_dir}/generator_system.txt').format(task_reward_signature_string=reward_signature)
    critic_system = file_to_string(f'{prompt_dir}/critic_system.txt')
    analyzer_system = file_to_string(f'{prompt_dir}/analyzer_system.txt')
    synthesizer_system = file_to_string(f'{prompt_dir}/synthesizer_system.txt').format(task_reward_signature_string=reward_signature)

    initial_system = initial_system.format(task_reward_signature_string=reward_signature) + code_output_tip
    initial_user = initial_user.format(task_obs_code_string=task_obs_code_string, task_description=task_description)
    messages = [{"role": "system", "content": initial_system}, {"role": "user", "content": initial_user}]

    task_code_string = task_code_string.replace(task, task+suffix)
    # Create Task YAML files
    create_task(ISAAC_ROOT_DIR, cfg.env.task, cfg.env.env_name, suffix)

    DUMMY_FAILURE = -10000.
    max_successes = []
    max_successes_reward_correlation = []
    execute_rates = []
    best_code_paths = []
    max_success_overall = DUMMY_FAILURE
    max_success_reward_correlation_overall = DUMMY_FAILURE
    max_reward_code_path = None 
    best_model_path = None  # <--- 新增这一行：初始化最佳模型路径
    MODEL_POOL = ["gpt-5-nano", "deepseek-v3", "gemini-3-flash-preview", "gpt-4.1-mini"]

    # Eureka generation loop
    # 2. Eureka 2.0 主循环 (Evolution Loop)
    # =====================================================
    for iter in range(cfg.iteration):
        logging.info(f"\n{'='*20} Iteration {iter} Starts {'='*20}")
        
        # 本轮最终选拔出的候选代码 (目标：12个)
        final_iter_candidates = [] 

        # =====================================================
        # Stage 1: 全排列生成 (4 Generators * 6 Permutations)
        # =====================================================
        for gen_idx, generator_model in enumerate(MODEL_POOL):
            logging.info(f"\n[ROLE ROTATION] Generator: {generator_model} (Round {gen_idx+1}/4)")
            
            # 全排列逻辑：找出剩下3个模型
            other_models = [m for m in MODEL_POOL if m != generator_model]
            permutations = list(itertools.permutations(other_models)) 
            
            generator_seeds = [] 
            
            # --- 1.1 生成 6 个种子 ---
            for perm_idx, (critic_model, analyzer_model, synthesizer_model) in enumerate(permutations):
                sample_id = perm_idx
                logging.info(f"  > Generating Seed {sample_id+1}/6 | Aux: C={critic_model}, A={analyzer_model}, S={synthesizer_model}")
                
                # 重试机制 (最多3次)
                for attempt in range(3):
                    try:
                        # (A) Generator 生成
                        gen_messages = [
                            {"role": "system", "content": generator_system}, 
                            {"role": "user", "content": initial_user}
                        ]
                        gen_resp = openai.ChatCompletion.create(
                            model=generator_model, messages=gen_messages, temperature=1.0, n=1 
                        )
                        raw_code = gen_resp["choices"][0]["message"]["content"]
                        
                        # (B) 清洗 & (C) 1-Step 质检
                        full_code = process_code_string(raw_code)
                        if full_code:
                            is_valid, log_path = validate_reward_code(
                                full_code, task, suffix, ISAAC_ROOT_DIR, iter, f"{gen_idx}_{sample_id}", attempt
                            )
                            if is_valid:
                                logging.info("    [PASS] Code Validated!")
                                generator_seeds.append({
                                    "code": full_code,
                                    "roles": [generator_model, critic_model, analyzer_model, synthesizer_model]
                                })
                                break 
                            else:
                                logging.warning(f"    [FAIL] Validation Failed.")
                    except Exception as e:
                        logging.error(f"    [API Error] {e}")
                        time.sleep(1)

            logging.info(f"  >>> Generator {generator_model} collected {len(generator_seeds)} valid seeds.")

            # =====================================================
            # Stage 2: 两两杂交融合 (C(6,2) = 15 Pairs)
            # =====================================================
            if len(generator_seeds) < 2:
                continue 
                
            logging.info(f"  > Starting Crossover (C({len(generator_seeds)},2)) for {generator_model}...")
            pairs = list(itertools.combinations(generator_seeds, 2))
            
            fused_codes = []
            fusion_model = "gpt-4.1-mini" # 为了稳定，使用固定融合模型
            
            for p_idx, (parent_a, parent_b) in enumerate(pairs):
                fusion_content = f"Please fuse these two reward functions into a better one.\n\nCODE A:\n{parent_a['code']}\n\nCODE B:\n{parent_b['code']}"
                fusion_msgs = [
                    {"role": "system", "content": synthesizer_system}, 
                    {"role": "user", "content": fusion_content}
                ]
                try:
                    f_resp = openai.ChatCompletion.create(model=fusion_model, messages=fusion_msgs, temperature=0.5, n=1)
                    f_code = process_code_string(f_resp["choices"][0]["message"]["content"])
                    
                    # 融合后立刻质检
                    if f_code:
                        is_valid, _ = validate_reward_code(f_code, task, suffix, ISAAC_ROOT_DIR, iter, f"fuse_{gen_idx}_{p_idx}", 0)
                        if is_valid:
                            fused_codes.append(f_code)
                except Exception as e:
                    pass 

            # =====================================================
            # Stage 3: 选拔 Top 3 (Selection)
            # =====================================================
            if len(fused_codes) > 0:
                top_3 = fused_codes[:3]
                final_iter_candidates.extend(top_3)
                logging.info(f"  >>> Selected Top {len(top_3)} candidates from {generator_model}.")

        # =====================================================
        # Stage 4: 阶梯式训练 (Execution & Ladder Training)
        # =====================================================
        if not final_iter_candidates:
            logging.warning("!!! No candidates generated. Skipping training. !!!")
            max_successes.append(0.0)
            max_successes_reward_correlation.append(0.0) # 补零防止报错
            execute_rates.append(0.0)
            best_code_paths.append(None)
            continue

        logging.info(f"\n--- Starting Ladder Training for {len(final_iter_candidates)} Candidates ---")
        
        # 创新点 1: 阶梯步数
        ladder_steps = [1500, 1500, 3000, 4500, 4500]
        current_max_iter = ladder_steps[iter] if iter < len(ladder_steps) else 4500
        
        rl_runs = []
        code_paths_this_iter = []
        
        for idx, candidate_code in enumerate(final_iter_candidates):
            run_id = f"iter{iter}_cand{idx}"
            output_file = f"{ISAAC_ROOT_DIR}/tasks/{task.lower()}{suffix.lower()}.py"
            with open(output_file, 'w') as f:
                f.write(candidate_code)
            shutil.copy(output_file, f"env_{run_id}.py")
            code_paths_this_iter.append(f"env_{run_id}.py")
            
            # 构造命令
            cmd_args = [
                'python', '-u', f'{ISAAC_ROOT_DIR}/train.py',  
                'hydra/output=subprocess',
                f'task={task}{suffix}', 
                f'wandb_activate={cfg.use_wandb}',
                f'wandb_entity={cfg.wandb_username}', 
                f'wandb_project={cfg.wandb_project}',
                f'headless={not cfg.capture_video}', 
                f'capture_video={cfg.capture_video}', 
                'force_render=False',
                f'max_iterations={current_max_iter}' # 阶梯步数
            ]

            # 创新点 3: 策略继承
            if iter > 0 and best_model_path and os.path.exists(best_model_path):
                logging.info(f"  [{run_id}] Inheriting Policy: {best_model_path}")
                cmd_args.append(f"checkpoint={best_model_path}")
            
            rl_filepath = f"env_{run_id}.txt"
            with open(rl_filepath, 'w') as f:
                # 串行执行以保证稳定
                process = subprocess.Popen(cmd_args, stdout=f, stderr=f)
                process.wait()
            rl_runs.append(rl_filepath)

        # =====================================================
        # Stage 5: 结果收集与优胜劣汰
        # =====================================================
        iter_successes = []
        iter_correlations = [] # 收集相关性
        best_run_idx = -1
        current_iter_max = -1.0

        for idx, log_path in enumerate(rl_runs):
            try:
                # 解析日志
                with open(log_path, 'r') as f:
                    content = f.read()
                
                # 提取 Tensorboard 路径
                tb_dir = None
                for line in content.split('\n'):
                    if "Tensorboard Directory:" in line:
                        tb_dir = line.split(':')[-1].strip()
                        break
                
                if tb_dir:
                    logs = load_tensorboard_logs(tb_dir)
                    
                    # 1. 获取成功率
                    if 'consecutive_successes' in logs:
                        score = max(logs['consecutive_successes'])
                        iter_successes.append(score)
                        
                        # 更新本轮最佳
                        if score > current_iter_max:
                            current_iter_max = score
                            best_run_idx = idx
                            # 更新策略继承路径
                            run_dir = os.path.dirname(tb_dir)
                            model_dir = os.path.join(run_dir, "nn")
                            pth_name = f"{task}{suffix}.pth"
                            potential_path = os.path.join(model_dir, pth_name)
                            if os.path.exists(potential_path):
                                best_model_path = potential_path 
                    else:
                        iter_successes.append(0.0)
                    
                    # 2. 获取 Reward Correlation (补回缺失的逻辑)
                    if "gt_reward" in logs and "gpt_reward" in logs:
                        gt = np.array(logs["gt_reward"])
                        gpt = np.array(logs["gpt_reward"])
                        corr = np.corrcoef(gt, gpt)[0, 1]
                        iter_correlations.append(corr)
                    else:
                        iter_correlations.append(0.0)
                else:
                    iter_successes.append(0.0)
                    iter_correlations.append(0.0)
            except Exception as e:
                logging.error(f"Error parsing log {log_path}: {e}")
                iter_successes.append(0.0)
                iter_correlations.append(0.0)

        # 统计本轮数据并存入全局变量
        if len(iter_successes) > 0:
            iter_best_score = max(iter_successes)
            iter_execute_rate = sum([1 for s in iter_successes if s > 0]) / len(final_iter_candidates)
            
            # 计算 best run 的 correlation
            best_corr = 0.0
            if best_run_idx >= 0 and best_run_idx < len(iter_correlations):
                best_corr = iter_correlations[best_run_idx]

            # 更新全局列表
            max_successes.append(iter_best_score)
            execute_rates.append(iter_execute_rate)
            max_successes_reward_correlation.append(best_corr) # <--- 补回来了
            
            if best_run_idx >= 0:
                best_code_paths.append(code_paths_this_iter[best_run_idx])
                if iter_best_score > max_success_overall:
                    max_success_overall = iter_best_score
                    max_success_reward_correlation_overall = best_corr # <--- 补回来了
                    max_reward_code_path = code_paths_this_iter[best_run_idx]
            else:
                best_code_paths.append(None)
                
            logging.info(f"Iteration {iter} Stats: Max Success={iter_best_score}, Correlation={best_corr}")
        else:
            max_successes.append(0.0)
            max_successes_reward_correlation.append(0.0)
            execute_rates.append(0.0)
            best_code_paths.append(None)

    # =====================================================
    # Stage 6: 全局大结局 (Final Evaluation)
    # =====================================================
    logging.info(f"\n{'='*20} ALL ITERATIONS FINISHED {'='*20}")
    
    # 绘图 (现在变量齐全了，不会报错)
    try:
        fig, axs = plt.subplots(2, figsize=(6, 6))
        x_axis = np.arange(len(max_successes))
        axs[0].plot(x_axis, np.array(max_successes))
        axs[0].set_title("Max Success")
        axs[1].plot(x_axis, np.array(execute_rates))
        axs[1].set_title("Execute Rate")
        plt.savefig('summary.png')
        np.savez('summary.npz', 
                 max_successes=max_successes, 
                 execute_rates=execute_rates,
                 best_code_paths=best_code_paths,
                 max_successes_reward_correlation=max_successes_reward_correlation) # <--- 完美闭环
    except Exception as e:
        logging.warning(f"Plotting failed: {e}")

    # 最终评估
    if max_reward_code_path:
        logging.info(f"Evaluating Best Code: {max_reward_code_path}")
        output_file = f"{ISAAC_ROOT_DIR}/tasks/{task.lower()}{suffix.lower()}.py"
        shutil.copy(max_reward_code_path, output_file)
        
        for i in range(cfg.num_eval):
            cmd = [
                'python', '-u', f'{ISAAC_ROOT_DIR}/train.py',  
                'hydra/output=subprocess',
                f'task={task}{suffix}', 
                'headless=True', 'force_render=False',
                f'seed={i+100}', 'max_iterations=2000'
            ]
            if best_model_path:
                cmd.append(f"checkpoint={best_model_path}")
            
            logging.info(f"  > Final Eval Run {i+1}...")
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    logging.info("EUREKA 2.0 WORKFLOW COMPLETED.")

if __name__ == "__main__":
    main()