from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv

load_dotenv()


llm= HuggingFacePipeline.from_model_id(
    model_id="zai-org/GLM-5.1",
    task="text-generation",
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100

    )

)

model= ChatHuggingFace(llm=llm)
response= model.invoke("What is the capital of France?")

print(response.content)