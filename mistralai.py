from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser


load_dotenv()
llm= ChatMistralAI(
    model='mistral-small-2506'
)
class Movie(BaseModel):
    title: str
    director: str
    cast: List[str]
    release_year: Optional[int]
    genre: List[str]
    rating: Optional[float]
    summary: str



parser= PydanticOutputParser(pydantic_object= Movie)


chat_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Extract movie information from the given paragraph {format_instructions}"""
    ),
    (
        "human",
        "{text_input}"
    )
])
para=input("Give your paragraph: ")
final_prompt= chat_prompt.invoke(
    {"text_input": para,
    "format_instructions": parser.get_format_instructions()
    }
)
response= llm.invoke(final_prompt)
print(response.content)

#response= llm.invoke("Directed by Greta Gerwig and starring Margot Robbie and Ryan Gosling, the 2023 Barbie movie is a vibrant, satirical fantasy that follows Stereotypical Barbie as she leaves the matriarchal utopia of Barbieland for the Real World after experiencing an existential crisis marked by thoughts of mortality and physical imperfections like flat feet. Accompanied by a hitchhiking Ken, she discovers that the real world is a complex patriarchy—a revelation that inspires Ken to return and overthrow Barbieland’s social order, transforming it into a male-dominated Kendom centered on horses and brewskis. Barbie, meanwhile, teams up with a Mattel employee named Gloria (America Ferrera) and her daughter Sasha, eventually using Gloria’s powerful monologue about the impossible standards of womanhood to deprogram the other Barbies and reclaim their world. The film concludes not with a simple return to the status quo, but with a profound shift: the Kens are encouraged to find their own identities (I am Kenough), and Barbie chooses to leave her perfect plastic life behind to become a human, embracing the messiness, aging, and deep emotions of real life under the name Barbara Handler. Can you please extract the summary and key information about the movie?")

