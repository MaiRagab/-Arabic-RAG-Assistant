import requests
from getpass import getpass

api_key = getpass("Enter your Groq API Key: ")

url = "https://api.groq.com/openai/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

data = {
    "model": "openai/gpt-oss-120b",
    "messages": [
        {
            "role": "user",
            "content": "اشرح مفهوم RAG في جملة واحدة باللغة العربية."
        }
    ],
    "temperature": 0,
    "max_completion_tokens": 1024
}

response = requests.post(
    url, headers=headers, json=data, timeout=90
)

if response.status_code == 200:
    answer = response.json()["choices"][0]["message"]["content"]
    print("\nAPI connected successfully!")
    print("Answer:", answer)
else:
    print("Error:", response.status_code)
    print(response.text)