from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
load_dotenv()

llm= ChatMistralAI(
    model="mistral-small-2506"
)

class Person(BaseModel):
    name: str = Field(description="name of the person")
    age: int = Field(description= "age of the person")
    city: str = Field(description= "City of the person")

class Breakfast(BaseModel):
    food: str = Field(description="name of the food")
    drink: str = Field(description="name of the drink")

parser1= PydanticOutputParser(pydantic_object= Person)
parser2= PydanticOutputParser(pydantic_object= Breakfast)

template1=PromptTemplate(
    template= "Generate the name, age and city of a fictional {country} person \n {format_instructions}",
    input_variables= ["country"],
    partial_variables= {"format_instructions": parser1.get_format_instructions()}

)

template2=PromptTemplate(
    template= "What does an ideal breakfast look like for \n {person} \n {format_instructions}",
    input_variables= ["person"],
    partial_variables= {"format_instructions": parser2.get_format_instructions()}

)

chain= template1 | llm | parser1 | template2 | llm | parser2 

result= chain.invoke({'country': 'America'})

print(result)

#chain.get_graph().print_ascii()