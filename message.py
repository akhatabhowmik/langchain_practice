from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from dotenv import load_dotenv

load_dotenv()

llm= HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct:together",
    task='text-generation'
)
model= ChatHuggingFace(llm=llm)

messages= [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Tell me about Langchain")
]

response= model.invoke(messages)

messages.append(AIMessage(content=response.content))

print(messages)