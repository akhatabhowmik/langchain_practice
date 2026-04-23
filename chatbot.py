from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

llm= HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct:together",
    task="text-generation"
)

model= ChatHuggingFace(llm=llm)

chat_history= [
    SystemMessage(content="You are a helpful assistant.")
]
while True:
    user_input= input("User: ")
    chat_history.append(HumanMessage(content=user_input))
    if user_input=='exit':
        break
    result= model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print("Bot:", result.content)

print(chat_history)