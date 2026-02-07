import requests
import json

url = "https://api.openai-hk.com/v1/chat/completions"

headers = {
    "Content-Type": "application/json",
    "Authorization": "Bearer hk-ysspof1000006732d7198aa9ff09e5c8ab3489bb6b726a2f"
}
global null
null = ''

#数据输入模板
data = {
    "max_tokens": 1200,
    "model": "gpt-4o-2024-08-06",
    "temperature": 0.8,
    "top_p": 1,
    "presence_penalty": 1,
    "messages": [
        {
            "role": "system",
            "content": "You are ChatGPT, a large language model trained by OpenAI. Answer as concisely as possible."
        },
        {
            "role": "user",
            "content": "hello"
        }
    ]
}

#gpt批次生成reward函数
def get_openai_response(content):
    response = requests.post(url, headers=headers, data=json.dumps(content).encode("utf-8"))
    result = response.content.decode("utf-8")
    return result

#首轮生成建立函数
def gpt_get_content(user_prompt, system_prompt, model):
    data = {
    "max_tokens": 3000,
    "model": model,
    "temperature": 0.8,
    "top_p": 1,
    "presence_penalty": 1,
    "messages": [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
                ]
        }
    response = requests.post(url, headers=headers, data=json.dumps(data).encode('utf-8') )
    #result = eval(response.content.decode("utf-8"))
    result = json.loads(response.content.decode("utf-8"))
    return result["choices"][0]["message"]["content"]

#根据message信息进行回复
def gpt_get_content_messages(model, messages):
    data = {
    "max_tokens": 3000,
    "model": model,
    "temperature": 0.8,
    "top_p": 1,
    "presence_penalty": 1,
    "messages": messages
        }
    response = requests.post(url, headers=headers, data=json.dumps(data).encode('utf-8') )
    result = json.loads(response.content.decode("utf-8"))
    return result["choices"][0]["message"]["content"]

#大模型辩论使用
def gpt_get_content_messages_llm(model, messages):
    data = {
    "max_tokens": 3000,
    "model": model,
    "temperature": 0.8,
    "top_p": 1,
    "presence_penalty": 1,
    "messages": messages
        }
    response = requests.post(url, headers=headers, data=json.dumps(data).encode('utf-8') )
    result = json.loads(response.content.decode("utf-8"))
    return result

#大模型辩论使用
def gpt_get_content_messages_llm2(model, prompt):
    data = {
    "max_tokens": 3000,
    "model": model,
    "temperature": 0.8,
    "top_p": 1,
    "presence_penalty": 1,
    "messages": [
        {
            "role": "system",
            "content": "You are ChatGPT, a large language model trained by OpenAI. Answer as concisely as possible."
        },
        {
            "role": "user",
            "content": prompt
        }
                ]
        }
    response = requests.post(url, headers=headers, data=json.dumps(data).encode('utf-8') )
    result = json.loads(response.content.decode("utf-8"))
    return result


#第二轮迭代生成奖励函数
def multi_gpt_get_content(initial_system, initial_user, assistant_prompt, user_prompt, model):
    data = {
    "max_tokens": 3000,
    "model": model,
    "temperature": 0.8,
    "top_p": 1,
    "presence_penalty": 1,
    "messages": [
        {"role": "system","content": initial_system},
        {"role": "user","content": initial_user},
        {"role": "assistant","content": assistant_prompt},
        {"role": "user","content": user_prompt}
        ]
        }
    response = requests.post(url, headers=headers, data=json.dumps(data).encode('utf-8') )
    result = json.loads(response.content.decode("utf-8"))
    return result["choices"][0]["message"]["content"]

#两个大模型进行对话
def multi_llm_communication(system_prompt, user_prompt,task):
    task_info = "Note that you need to optimize the reward function for the ultimate goal" + task 
    data = {
    "max_tokens": 3000,
    "model": "gpt-4-0125-preview",
    "temperature": 0.8,
    "top_p": 1,
    "presence_penalty": 1,
    "messages": [
        {"role": "system","content": system_prompt},
        {"role": "user","content": user_prompt},
        {"role": "user","content": task_info},
        ]
        }
    response = requests.post(url, headers=headers, data=json.dumps(data).encode('utf-8') )
    result = json.loads(response.content.decode("utf-8"))
    return result["choices"][0]["message"]["content"]

def multi_llm_communication_task(system_prompt, user_prompt,task):
    
    task_info = "Note that you need to optimize the reward function for the ultimate goal:" + task 
    
    user_prompt = user_prompt + task_info
    
    data = {
    "max_tokens": 3000,
    "model": "gpt-4-0125-preview",
    "temperature": 0.8,
    "top_p": 1,
    "presence_penalty": 1,
    "messages": [
        {"role": "system","content": system_prompt},
        {"role": "user","content": user_prompt},
        ]
        }
    response = requests.post(url, headers=headers, data=json.dumps(data).encode('utf-8') )
    result = json.loads(response.content.decode("utf-8"))
    return result["choices"][0]["message"]["content"]

if __name__ == "__main__":
    result = (get_openai_response(data))
    print(result)
