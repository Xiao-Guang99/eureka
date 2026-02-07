import os
import subprocess
import shutil
import glob
import sys

# ================= 配置区域 =================
ITERATION = 0          # 第 0 轮
ISAAC_ROOT_DIR = "../isaacgymenvs/isaacgymenvs" # Isaac Gym 路径
TASK = "ShadowHand"    # 任务名
SUFFIX = "GPT"         # 后缀
MAX_STEPS = 1500       # 步数

#  目标文件夹 (你的代码藏在这里)
TARGET_FOLDER_NAME = "2026-02-06_16-22-40" 
# 自动拼凑完整路径
SOURCE_DIR = os.path.join("outputs", "eureka", TARGET_FOLDER_NAME) 
# ===========================================

def main():
    print(f"===  启动 (目标: {TARGET_FOLDER_NAME}) ===")
    
    # 1. 检查目录
    if not os.path.exists(SOURCE_DIR):
        print(f"❌ 错误：找不到目录 {SOURCE_DIR}")
        return

    # 2. 搜索代码文件
    search_pattern = os.path.join(SOURCE_DIR, f"env_iter{ITERATION}_*.py")
    files = glob.glob(search_pattern)
    candidate_files = [f for f in files if "run" in f or "cand" in f]
    candidate_files.sort()
    
    if not candidate_files:
        print("❌ 没找到代码文件！")
        return

    print(f"✅ 锁定 {len(candidate_files)} 个文件，准备开始训练...\n")

    for i, code_path in enumerate(candidate_files):
        log_path = code_path.replace(".py", "_rescue.txt")
        file_name = os.path.basename(code_path)
        
        print("\n" + "="*80)
        print(f" [{i+1}/{len(candidate_files)}] 正在训练: {file_name}")
        print(f"📄 日志保存至: {log_path}")
        print("="*80 + "\n")
        
        # 3. 复制到 Isaac Gym
        target_task_file = f"{ISAAC_ROOT_DIR}/tasks/{TASK.lower()}{SUFFIX.lower()}.py"
        shutil.copy(code_path, target_task_file)
        
        # 4. 构造命令
        cmd = [
            'python', '-u', f'{ISAAC_ROOT_DIR}/train.py',
            'hydra/output=subprocess',
            f'task={TASK}{SUFFIX}',
            'headless=True',
            'force_render=False',
            f'max_iterations={MAX_STEPS}'
        ]
        
        # 5. 核心修改：实时管道输出 (Tee)
        with open(log_path, 'w') as log_file:
            # 启动进程，把 stdout 接到管道里
            process = subprocess.Popen(
                cmd, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.STDOUT, # 错误也一起打印
                universal_newlines=True,  # 文本模式
                bufsize=1 # 行缓冲，确保实时性
            )
            
            # 逐行读取，一行都不漏
            for line in process.stdout:
                # A. 写入文件
                log_file.write(line)
                
                # B. 打印到屏幕 (带颜色增强)
                if "consecutive_successes" in line or "success" in line.lower():
                    # 绿色高亮成功率，让你一眼看到重点
                    GREEN = '\033[92m'
                    RESET = '\033[0m'
                    sys.stdout.write(f"{GREEN}{line}{RESET}")
                elif "FPS" in line:
                    # FPS 信息正常显示
                    sys.stdout.write(line)
                elif "Error" in line or "Exception" in line:
                    # 红色高亮错误
                    RED = '\033[91m'
                    RESET = '\033[0m'
                    sys.stdout.write(f"{RED}{line}{RESET}")
                else:
                    # 其他所有信息（初始化、环境加载等）全部打印
                    sys.stdout.write(line)
                
                sys.stdout.flush() # 强制刷新缓冲区，确保不卡顿

            process.wait()
            
        print(f"\n✅ {file_name} 训练结束！")

    print("\n===  所有任务全部完成 ===")

if __name__ == "__main__":
    main()