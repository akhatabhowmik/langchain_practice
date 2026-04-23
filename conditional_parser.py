from langchain_mistralai import ChatMistralAI
from langchain_huggingface import ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

llm= ChatMistralAI(
    model= 'mistral-small-2506'
)

parser= StrOutputParser()


class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative']= Field(description= 'Give the sentiment of the feedback as either negative or positive'),

parser2= PydanticOutputParser(pydantic_object= Feedback)
prompt1= PromptTemplate(
    template= 'Classify the sentiment of the following feedback text into positive or negative \n {text} \n {format_instructions}',
    input_variables= ['text'],
    partial_variables= ({'format_instructions': parser2.get_format_instructions()})
)


prompt2= PromptTemplate(
    template= 'Write an appropriate response to this positiv feedback \n {text}',
    input_variables= ['text'] 
)

prompt3= PromptTemplate(
    template= 'Write an appropriate response to this negative feedback \n {text}',
    input_variables= ['text']
)

classifier_chain= prompt1 | llm | parser2

branch_chain= RunnableBranch(
    (lambda x: x.sentiment== 'positive', prompt2 | llm | parser),
    (lambda x: x.sentiment == 'negative', prompt3 | llm | parser),
    RunnableLambda(lambda x: "couldn't find any sentiment")

)


chain= classifier_chain | branch_chain

result= chain.invoke({'text': 'this is a good phone'})

chain.get_graph().print_ascii()