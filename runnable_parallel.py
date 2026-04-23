from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm= ChatMistralAI(
    model='mistral-small-2506'

)

prompt1= PromptTemplate(
    template= 'Give the summary of the following {text}',
    input_variables= ['text']
)

prompt2= PromptTemplate(
    template= 'Give five key points for the following {topic}',
     input_variables=['topic']
)

parser= StrOutputParser()

parallel_chain= RunnableParallel({
    'summary' : prompt1 | llm | parser,
    'key_points' : prompt2| llm | parser
})

result= parallel_chain.invoke({'text': 'Langchain', 'topic': 'Langchain Runnables'})

print(result['summary'])
print(result['key_points'])