from langchain_core.prompts import ChatPromptTemplate
MessagesPlaceholder

chat_temp= ChatPromptTemplate([
    ('system', 'You are a helpful {domain} assistant'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human', 'Explain in simple terms about the {topic}')
])

prompt= chat_temp.invoke({'domain': 'math', 'topic': 'linear regression'})

print(prompt)
