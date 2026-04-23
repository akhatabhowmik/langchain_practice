from langchain_tavily import TavilySearch
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

search_tool= TavilySearch(max_results=5)

llm= ChatGroq(
    model="llama-3.3-70b-versatile",)

prompt= ChatPromptTemplate.from_template(
    """You are a helpful assistant that summarizes news articles. Use the following search results to create concise bullet points summarizing the main news events. Focus on the key details and avoid unnecessary information. {news}
    """
)

news_results= search_tool.run("Latest news on AI advancements in 2026")

chain= prompt | llm | StrOutputParser()

result= chain.invoke({'news': news_results})
print(result)