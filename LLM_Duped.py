import random

class LLM_Duped:
    def __init__(self):
        print("LLM is created")
    def predict(self, prompt):

        response_list= [
            'The smell of rain on dry earth is called petrichor, a scent caused by the release of specific plant oils and bacterial compounds.',

            'In a world made of code and logic, a single misplaced semicolon can be the difference between a masterpiece and a crash.',

           'The most ancient trees in the forest hold secrets in their rings that no history book has ever managed to record.'
        ]

        return {'response': random.choice(response_list)}

llm= LLM_Duped()


class PromptTemplate_duped:
    def __init__(self, template, input_variables):
        self.template = template
        self.input_variables= input_variables

    def format(self, input_dict):
        return self.template.format(**input_dict)

template= PromptTemplate_duped(
    template='Tell me something interesting about {topic}',
    input_variables=['topic']
)

class LLM_Chain:
    def __init__(self, prompt, llm):
        self.llm= llm
        self.prompt= prompt

    def run(self, input_dict):
        final_prompt= self.prompt.format(input_dict)
        result= self.llm.predict(final_prompt)

        return result['response']


chain= LLM_Chain(template, llm)

print(chain.run({'topic': 'trees'}))