import os
from langchain_openai import OpenAI, ChatOpenAI
from langchain_core.prompts import PromptTemplate

from langchain.agents import initialize_agent, AgentType
from langchain_community.agent_toolkits.load_tools import load_tools

#from langchain.chains import LLMChain
from dotenv import load_dotenv
from langfuse.callback import CallbackHandler

# Load environment variables FIRST
load_dotenv()

# Initialize Langfuse handler AFTER env vars are loaded
langfuse_handler = CallbackHandler(
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    host=os.getenv("LANGFUSE_BASE_URL")
)

def gen_pet_name(animal_type, pet_color):
    llm = OpenAI(temperature=0.7)

    prompt = PromptTemplate(
        input_variables=["animal_type", "pet_color"],
        template="I have a {animal_type} with {pet_color} color. Generate five name for it."
    )

    name_chain = prompt | llm
    response = name_chain.invoke(
        {"animal_type": animal_type, "pet_color": pet_color},
        config={"callbacks": [langfuse_handler]}
    )

    # Flush to ensure traces are sent to Langfuse
    langfuse_handler.flush()

    print(response)
    return response

def langchain_agent():
    # Use ChatOpenAI instead of OpenAI for better agent reasoning
    llm = ChatOpenAI(temperature=0, model="gpt-4.1")
    tools = load_tools(["wikipedia", "llm-math"], llm=llm)
    agent = initialize_agent(
        tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True
    )
    result = agent.invoke(
        {"input": "What is the average lifespan of a dog? Multiply the age by 3"},
        config={"callbacks": [langfuse_handler]}
    )

    # Flush to ensure traces are sent to Langfuse
    langfuse_handler.flush()

    print(result)

if __name__ == "__main__":
    langchain_agent()
    # gen_pet_name('dog', 'yellow')



