import os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from collections import defaultdict

def find_files_with_substring(directory, substring):
    matches = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if substring in file:
                matches.append(os.path.join(root, file))
    return matches

# def load_tensorboard_logs(path):
#     data = defaultdict(list)
#     event_acc = EventAccumulator(path)
#     event_acc.Reload()  # Load all data written so far

#     for tag in event_acc.Tags()["scalars"]:
#         events = event_acc.Scalars(tag)
#         for event in events:
#             data[tag].append(event.value)
    
#     return data

def load_tensorboard_logs(path):
    data = defaultdict(list)
    event_acc = EventAccumulator(path)
    
    # --- 核心修复：增加重试机制 ---
    max_retries = 5
    success = False
    for i in range(max_retries):
        try:
            event_acc.Reload()  # 尝试读取数据
            # 检查是否真的读到了数据，有时候 Reload 不报错但 Tags 是空的
            if event_acc.Tags()["scalars"]:
                success = True
                break
            else:
                print(f"[Eureka] 日志文件尚无内容，等待中... ({i+1}/{max_retries})")
                time.sleep(2)
        except Exception as e:
            print(f"[Eureka] 读取 TensorBoard 报错: {e}，正在重试 ({i+1}/{max_retries})...")
            time.sleep(2)
    
    if not success:
        print(f"[Warning] 经过 {max_retries} 次尝试后仍未读到有效日志：{path}")
        return data  # 返回空字典，防止主程序崩溃
    # ----------------------------

    for tag in event_acc.Tags()["scalars"]:
        events = event_acc.Scalars(tag)
        for event in events:
            data[tag].append(event.value)
    
    return data

import importlib.util

def import_class_from_file(file_path, function_name):
    spec = importlib.util.spec_from_file_location("module.name", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    
    function = getattr(module, function_name)
    return function