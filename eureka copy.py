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
    
    # Eureka generation loop
    for iter in range(cfg.iteration):
        # Get Eureka response
        responses = []
        response_cur = None
        total_samples = 0
        total_token = 0
        total_completion_token = 0
        chunk_size = cfg.sample if "gpt-3.5" in model else 4

        # Eureka generation loop
        # 注意：这里我们移除了原本的 while True 死循环，改用单次流程，
        # 因为我们的 Synthesizer 会确保输出固定数量的代码。
        
        logging.info(f"Iteration {iter}: Starting Multi-Agent Collaboration Workflow...")

        # ---------------------------------------------------------
        # 阶段 1: Generator (GPT-5-nano) 生成原始创意
        # ---------------------------------------------------------
        logging.info(f"  [1/4] Generator (GPT-5-nano) generating 6 raw samples...")
        
        # 构造 Generator 的消息
        gen_messages = [{"role": "system", "content": generator_system}, {"role": "user", "content": initial_user}]
        
        # 调用模型 1
        gen_responses = []
        try:
            gen_output = openai.ChatCompletion.create(
                model="gpt-5-nano",
                messages=gen_messages,
                temperature=cfg.temperature,
                n=6  # 按照计划生成 6 个样本
            )
            gen_responses = gen_output["choices"]
        except Exception as e:
            logging.error(f"Generator failed: {e}")
            continue # 跳过当前 Iteration

        # ---------------------------------------------------------
        # 阶段 2 & 3: Critic (DeepSeek) & Analyzer (Gemini) 并行分析
        # ---------------------------------------------------------
        verified_samples = []
        
        for idx, resp in enumerate(gen_responses):
            raw_code = resp["message"]["content"]
            logging.info(f"  Processing Sample {idx+1}/6...")

            # --- Critic 环节 ---
            critic_msg = [
                {"role": "system", "content": critic_system},
                {"role": "user", "content": f"Please review this reward function code:\n\n{raw_code}"}
            ]
            try:
                # 假设 deepseek-v3 可以通过 openai兼容接口调用
                critic_resp = openai.ChatCompletion.create(
                    model="deepseek-v3", 
                    messages=critic_msg,
                    temperature=0.0
                )
                critic_feedback = critic_resp["choices"][0]["message"]["content"]
            except Exception as e:
                logging.warning(f"Critic failed for sample {idx}: {e}")
                critic_feedback = "Critic analysis failed."

            # --- Analyzer 环节 ---
            analyzer_msg = [
                {"role": "system", "content": analyzer_system},
                {"role": "user", "content": f"Please analyze the dynamics of this reward function:\n\n{raw_code}"}
            ]
            try:
                # 假设 gemini-3-flash-preview 可以通过 openai兼容接口调用
                analyzer_resp = openai.ChatCompletion.create(
                    model="gemini-3-flash-preview", 
                    messages=analyzer_msg,
                    temperature=0.0
                )
                analysis_feedback = analyzer_resp["choices"][0]["message"]["content"]
            except Exception as e:
                logging.warning(f"Analyzer failed for sample {idx}: {e}")
                analysis_feedback = "Analyzer analysis failed."

            # 打包数据
            verified_samples.append({
                "id": idx,
                "raw_code": raw_code,
                "critic_feedback": critic_feedback,
                "analysis_feedback": analysis_feedback
            })

        # ---------------------------------------------------------
        # 阶段 4: Synthesizer (GPT-4.1-mini) 融合优选
        # ---------------------------------------------------------
        logging.info(f"  [4/4] Synthesizer (GPT-4.1-mini) fusing top 3 codes...")
        
        # 构造给 Synthesizer 的超级 Prompt
        # 我们把所有代码和分析报告转成 JSON 字符串喂给它
        context_str = json.dumps(verified_samples, indent=2)
        
        syn_messages = [
            {"role": "system", "content": synthesizer_system},
            {"role": "user", "content": f"Here are 6 raw reward proposals with their critique and analysis reports:\n{context_str}\n\nPlease synthesize the TOP 3 improved reward functions."}
        ]

        try:
            final_output = openai.ChatCompletion.create(
                model="gpt-4.1-mini",
                messages=syn_messages,
                temperature=cfg.temperature,
                n=3 # 最终输出 3 个
            )
            responses = final_output["choices"]
            cfg.sample = len(responses) # 强制同步样本数量，防止报错

        except Exception as e:
            logging.error(f"Synthesizer failed: {e}")
            continue

        # 更新统计数据 (Token数这里暂时简化，只计最后的)
        prompt_tokens = final_output["usage"]["prompt_tokens"]
        total_completion_token += final_output["usage"]["completion_tokens"]
        total_token += final_output["usage"]["total_tokens"]

        
        

        if cfg.sample == 1:
            logging.info(f"Iteration {iter}: GPT Output:\n " + responses[0]["message"]["content"] + "\n")

        # Logging Token Information
        logging.info(f"Iteration {iter}: Prompt Tokens: {prompt_tokens}, Completion Tokens: {total_completion_token}, Total Tokens: {total_token}")
        
        code_runs = [] 
        rl_runs = []
        for response_id in range(cfg.sample):
            response_cur = responses[response_id]["message"]["content"]
            logging.info(f"Iteration {iter}: Processing Code Run {response_id}")

            # Regex patterns to extract python code enclosed in GPT response
            patterns = [
                r'```python(.*?)```',
                r'```(.*?)```',
                r'"""(.*?)"""',
                r'""(.*?)""',
                r'"(.*?)"',
            ]
            for pattern in patterns:
                code_string = re.search(pattern, response_cur, re.DOTALL)
                if code_string is not None:
                    code_string = code_string.group(1).strip()
                    break
            code_string = response_cur if not code_string else code_string

            # --- 修复：增强代码清洗与解析逻辑 ---
            import textwrap # 记得在文件开头确认是否有 import textwrap，没有的话加在这里也可以
            
            # 1. 去除首尾空白
            code_string = code_string.strip()
            
            # 2. 自动修复缩进 (处理 GPT 输出带缩进的情况)
            code_string = textwrap.dedent(code_string)

            # 3. 只有当代码里完全没有 import 时，才尝试寻找 def 开头
            # (防止粗暴切除导致 @torch.jit.script 或 import 丢失)
            if "def compute_reward" not in code_string:
                logging.warning(f"Iteration {iter}: Code Run {response_id} does not contain 'def compute_reward'!")
                continue

            # Add the Eureka Reward Signature to the environment code
            try:
                gpt_reward_signature, input_lst = get_function_signature(code_string)
            except Exception as e:
                # --- 改进：打印具体报错信息以便调试 ---
                logging.error(f"Iteration {iter}: Code Run {response_id} cannot parse function signature!")
                logging.error(f"Error details: {e}")
                logging.error(f"Problematic Code Snippet:\n{code_string[:300]}...") # 只打印前300字符
                continue
            # -------------------------------------

            code_runs.append(code_string)
            reward_signature = [
                f"self.rew_buf[:], self.rew_dict = {gpt_reward_signature}",
                f"self.extras['gpt_reward'] = self.rew_buf.mean()",
                f"for rew_state in self.rew_dict: self.extras[rew_state] = self.rew_dict[rew_state].mean()",
            ]
            indent = " " * 8
            reward_signature = "\n".join([indent + line for line in reward_signature])
            if "def compute_reward(self)" in task_code_string:
                task_code_string_iter = task_code_string.replace("def compute_reward(self):", "def compute_reward(self):\n" + reward_signature)
            elif "def compute_reward(self, actions)" in task_code_string:
                task_code_string_iter = task_code_string.replace("def compute_reward(self, actions):", "def compute_reward(self, actions):\n" + reward_signature)
            else:
                raise NotImplementedError

            # Save the new environment code when the output contains valid code string!
            with open(output_file, 'w') as file:
                file.writelines(task_code_string_iter + '\n')
                file.writelines("from typing import Tuple, Dict" + '\n')
                file.writelines("import math" + '\n')
                file.writelines("import torch" + '\n')
                file.writelines("from torch import Tensor" + '\n')
                if "@torch.jit.script" not in code_string:
                    code_string = "@torch.jit.script\n" + code_string
                file.writelines(code_string + '\n')

            with open(f"env_iter{iter}_response{response_id}_rewardonly.py", 'w') as file:
                file.writelines(code_string + '\n')

            # Copy the generated environment code to hydra output directory for bookkeeping
            shutil.copy(output_file, f"env_iter{iter}_response{response_id}.py")

            # Find the freest GPU to run GPU-accelerated RL
            set_freest_gpu()
            
            # # Execute the python file with flags
            # rl_filepath = f"env_iter{iter}_response{response_id}.txt"
            # with open(rl_filepath, 'w') as f:
            #     process = subprocess.Popen(['python', '-u', f'{ISAAC_ROOT_DIR}/train.py',  
            #                                 'hydra/output=subprocess',
            #                                 f'task={task}{suffix}', f'wandb_activate={cfg.use_wandb}',
            #                                 f'wandb_entity={cfg.wandb_username}', f'wandb_project={cfg.wandb_project}',
            #                                 f'headless={not cfg.capture_video}', f'capture_video={cfg.capture_video}', 'force_render=False',
            #                                 f'max_iterations={cfg.max_iterations}'],
            #                                 stdout=f, stderr=f)
            # block_until_training(rl_filepath, log_status=True, iter_num=iter, response_id=response_id)
            # rl_runs.append(process)
            # Execute the python file with flags

            # --- 创新点：阶梯式训练 & 策略继承 ---
            ladder_steps = [1500, 1500, 3000, 4500, 4500] # 前两轮快一点，后面慢一点
            current_max_iter = ladder_steps[iter] if iter < len(ladder_steps) else 4500
            
            cmd_args = ['python', '-u', f'{ISAAC_ROOT_DIR}/train.py',  
                        'hydra/output=subprocess',
                        f'task={task}{suffix}', f'wandb_activate={cfg.use_wandb}',
                        f'wandb_entity={cfg.wandb_username}', f'wandb_project={cfg.wandb_project}',
                        f'headless={not cfg.capture_video}', f'capture_video={cfg.capture_video}', 'force_render=False',
                        f'max_iterations={current_max_iter}'] # 这里用了动态步数

            # 如果有上一轮的最佳模型，就继承它
            if iter > 0 and best_model_path and os.path.exists(best_model_path):
                logging.info(f"  >>> Inheriting Policy from: {best_model_path}")
                cmd_args.append(f"checkpoint={best_model_path}")

            rl_filepath = f"env_iter{iter}_response{response_id}.txt"
            with open(rl_filepath, 'w') as f:
                process = subprocess.Popen(cmd_args, stdout=f, stderr=f)
            # ----------------------------------------

            block_until_training(rl_filepath, log_status=True, iter_num=iter, response_id=response_id)
            rl_runs.append(process)
        
        # Gather RL training results and construct reward reflection
        code_feedbacks = []
        contents = []
        successes = []
        reward_correlations = []
        code_paths = []
        
        exec_success = False 
        for response_id, (code_run, rl_run) in enumerate(zip(code_runs, rl_runs)):
            rl_run.communicate()
            rl_filepath = f"env_iter{iter}_response{response_id}.txt"
            code_paths.append(f"env_iter{iter}_response{response_id}.py")
            try:
                with open(rl_filepath, 'r') as f:
                    stdout_str = f.read() 
            except: 
                content = execution_error_feedback.format(traceback_msg="Code Run cannot be executed due to function signature error! Please re-write an entirely new reward function!")
                content += code_output_tip
                contents.append(content) 
                successes.append(DUMMY_FAILURE)
                reward_correlations.append(DUMMY_FAILURE)
                continue

            content = ''
            traceback_msg = filter_traceback(stdout_str)

            if traceback_msg == '':
                # If RL execution has no error, provide policy statistics feedback
                exec_success = True
                lines = stdout_str.split('\n')
                for i, line in enumerate(lines):
                    if line.startswith('Tensorboard Directory:'):
                        break 
                tensorboard_logdir = line.split(':')[-1].strip() 
                tensorboard_logs = load_tensorboard_logs(tensorboard_logdir)
                max_iterations = np.array(tensorboard_logs['gt_reward']).shape[0]
                epoch_freq = max(int(max_iterations // 10), 1)
                
                content += policy_feedback.format(epoch_freq=epoch_freq)
                
                # Compute Correlation between Human-Engineered and GPT Rewards
                if "gt_reward" in tensorboard_logs and "gpt_reward" in tensorboard_logs:
                    gt_reward = np.array(tensorboard_logs["gt_reward"])
                    gpt_reward = np.array(tensorboard_logs["gpt_reward"])
                    reward_correlation = np.corrcoef(gt_reward, gpt_reward)[0, 1]
                    reward_correlations.append(reward_correlation)

                # Add reward components log to the feedback
                for metric in tensorboard_logs:
                    if "/" not in metric:
                        metric_cur = ['{:.2f}'.format(x) for x in tensorboard_logs[metric][::epoch_freq]]
                        metric_cur_max = max(tensorboard_logs[metric])
                        metric_cur_mean = sum(tensorboard_logs[metric]) / len(tensorboard_logs[metric])
                        if "consecutive_successes" == metric:
                            successes.append(metric_cur_max)
                        metric_cur_min = min(tensorboard_logs[metric])
                        if metric != "gt_reward" and metric != "gpt_reward":
                            if metric != "consecutive_successes":
                                metric_name = metric 
                            else:
                                metric_name = "task_score"
                            content += f"{metric_name}: {metric_cur}, Max: {metric_cur_max:.2f}, Mean: {metric_cur_mean:.2f}, Min: {metric_cur_min:.2f} \n"                    
                        else:
                            # Provide ground-truth score when success rate not applicable
                            if "consecutive_successes" not in tensorboard_logs:
                                content += f"ground-truth score: {metric_cur}, Max: {metric_cur_max:.2f}, Mean: {metric_cur_mean:.2f}, Min: {metric_cur_min:.2f} \n"                    
                code_feedbacks.append(code_feedback)
                content += code_feedback  
            else:
                # Otherwise, provide execution traceback error feedback
                successes.append(DUMMY_FAILURE)
                reward_correlations.append(DUMMY_FAILURE)
                content += execution_error_feedback.format(traceback_msg=traceback_msg)

            content += code_output_tip
            contents.append(content) 
        
        # Repeat the iteration if all code generation failed
        if not exec_success and cfg.sample != 1:
            execute_rates.append(0.)
            max_successes.append(DUMMY_FAILURE)
            max_successes_reward_correlation.append(DUMMY_FAILURE)
            best_code_paths.append(None)
            logging.info("All code generation failed! Repeat this iteration from the current message checkpoint!")
            continue

        # Select the best code sample based on the success rate
        if len(successes) == 0:
            logging.error("本轮所有代码均无法解析或执行，跳过本轮...")
            continue

        best_sample_idx = np.argmax(np.array(successes))
        best_content = contents[best_sample_idx]
            
        max_success = successes[best_sample_idx]
        max_success_reward_correlation = reward_correlations[best_sample_idx]
        execute_rate = np.sum(np.array(successes) >= 0.) / cfg.sample

        # Update the best Eureka Output
        if max_success > max_success_overall:
            max_success_overall = max_success
            max_success_reward_correlation_overall = max_success_reward_correlation
            max_reward_code_path = code_paths[best_sample_idx]

        execute_rates.append(execute_rate)
        max_successes.append(max_success)
        max_successes_reward_correlation.append(max_success_reward_correlation)
        best_code_paths.append(code_paths[best_sample_idx])

        logging.info(f"Iteration {iter}: Max Success: {max_success}, Execute Rate: {execute_rate}, Max Success Reward Correlation: {max_success_reward_correlation}")
        logging.info(f"Iteration {iter}: Best Generation ID: {best_sample_idx}")
        logging.info(f"Iteration {iter}: GPT Output Content:\n" +  responses[best_sample_idx]["message"]["content"] + "\n")
        logging.info(f"Iteration {iter}: User Content:\n" + best_content + "\n")

        # --- 创新点：提取最佳模型的路径供下一轮继承 ---
        try:
            # 重新读取最佳样本的日志文件，找到 checkpoint 路径
            best_log_path = f"env_iter{iter}_response{best_sample_idx}.txt"
            with open(best_log_path, 'r') as f:
                log_content = f.read()
                # 从日志中找 Tensorboard Directory
                for line in log_content.split('\n'):
                    if "Tensorboard Directory:" in line:
                        tb_dir = line.split(':')[-1].strip()
                        # 推导 .pth 文件的位置
                        # 假设结构是 runs/TaskName/nn/TaskName.pth
                        # tb_dir 是 runs/TaskName/summaries
                        run_dir = os.path.dirname(tb_dir) 
                        model_dir = os.path.join(run_dir, "nn")
                        # 这里的 task 名称可能需要根据实际文件名微调，通常是 task.pth
                        pth_name = f"{task}{suffix}.pth" 
                        best_model_path = os.path.join(model_dir, pth_name)
                        break
        except Exception as e:
            logging.warning(f"Failed to extract best model path: {e}")
        # -----------------------------------------------
            
        # Plot the success rate
        fig, axs = plt.subplots(2, figsize=(6, 6))
        fig.suptitle(f'{cfg.env.task}')

        x_axis = np.arange(len(max_successes))

        axs[0].plot(x_axis, np.array(max_successes))
        axs[0].set_title("Max Success")
        axs[0].set_xlabel("Iteration")

        axs[1].plot(x_axis, np.array(execute_rates))
        axs[1].set_title("Execute Rate")
        axs[1].set_xlabel("Iteration")

        fig.tight_layout(pad=3.0)
        plt.savefig('summary.png')
        np.savez('summary.npz', max_successes=max_successes, execute_rates=execute_rates, best_code_paths=best_code_paths, max_successes_reward_correlation=max_successes_reward_correlation)

        if len(messages) == 2:
            messages += [{"role": "assistant", "content": responses[best_sample_idx]["message"]["content"]}]
            messages += [{"role": "user", "content": best_content}]
        else:
            assert len(messages) == 4
            messages[-2] = {"role": "assistant", "content": responses[best_sample_idx]["message"]["content"]}
            messages[-1] = {"role": "user", "content": best_content}

        # Save dictionary as JSON file
        with open('messages.json', 'w') as file:
            json.dump(messages, file, indent=4)
    
    # Evaluate the best reward code many times
    if max_reward_code_path is None: 
        logging.info("All iterations of code generation failed, aborting...")
        logging.info("Please double check the output env_iter*_response*.txt files for repeating errors!")
        exit()
    logging.info(f"Task: {task}, Max Training Success {max_success_overall}, Correlation {max_success_reward_correlation_overall}, Best Reward Code Path: {max_reward_code_path}")
    logging.info(f"Evaluating best reward code {cfg.num_eval} times")
    shutil.copy(max_reward_code_path, output_file)
    
    eval_runs = []
    for i in range(cfg.num_eval):
        set_freest_gpu()
        
        # Execute the python file with flags
        rl_filepath = f"reward_code_eval{i}.txt"
        with open(rl_filepath, 'w') as f:
            process = subprocess.Popen(['python', '-u', f'{ISAAC_ROOT_DIR}/train.py',  
                                        'hydra/output=subprocess',
                                        f'task={task}{suffix}', f'wandb_activate={cfg.use_wandb}',
                                        f'wandb_entity={cfg.wandb_username}', f'wandb_project={cfg.wandb_project}',
                                        f'headless={not cfg.capture_video}', f'capture_video={cfg.capture_video}', 'force_render=False', f'seed={i}',
                                        ],
                                        stdout=f, stderr=f)

        block_until_training(rl_filepath)
        eval_runs.append(process)

    reward_code_final_successes = []
    reward_code_correlations_final = []
    for i, rl_run in enumerate(eval_runs):
        rl_run.communicate()
        rl_filepath = f"reward_code_eval{i}.txt"
        with open(rl_filepath, 'r') as f:
            stdout_str = f.read() 
        lines = stdout_str.split('\n')
        for i, line in enumerate(lines):
            if line.startswith('Tensorboard Directory:'):
                break 
        tensorboard_logdir = line.split(':')[-1].strip() 
        tensorboard_logs = load_tensorboard_logs(tensorboard_logdir)
        max_success = max(tensorboard_logs['consecutive_successes'])
        reward_code_final_successes.append(max_success)

        if "gt_reward" in tensorboard_logs and "gpt_reward" in tensorboard_logs:
            gt_reward = np.array(tensorboard_logs["gt_reward"])
            gpt_reward = np.array(tensorboard_logs["gpt_reward"])
            reward_correlation = np.corrcoef(gt_reward, gpt_reward)[0, 1]
            reward_code_correlations_final.append(reward_correlation)

    logging.info(f"Final Success Mean: {np.mean(reward_code_final_successes)}, Std: {np.std(reward_code_final_successes)}, Raw: {reward_code_final_successes}")
    logging.info(f"Final Correlation Mean: {np.mean(reward_code_correlations_final)}, Std: {np.std(reward_code_correlations_final)}, Raw: {reward_code_correlations_final}")
    np.savez('final_eval.npz', reward_code_final_successes=reward_code_final_successes, reward_code_correlations_final=reward_code_correlations_final)


if __name__ == "__main__":
    main()