import os
import json
import re
from typing import List
from pydantic import BaseModel, Field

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


# ============================================================================
# Structured Output Models
# ============================================================================

class AgentAnalysisResult(BaseModel):
    """Structured output schema for agent results"""
    query: str = Field(description="The original query")
    final_answer: str = Field(description="The agent's final answer")
    tools_used: List[str] = Field(description="List of tools the agent used")
    reasoning_steps: List[str] = Field(description="Agent's reasoning steps")
    numeric_result: float = Field(default=0.0, description="Extracted numeric result if applicable")


def langchain_agent_structured():
    """
    Agent that returns structured JSON output instead of plain text.
    This version captures all the agent's work and returns it as a structured object.
    """
    # Use ChatOpenAI instead of OpenAI for better agent reasoning
    llm = ChatOpenAI(temperature=0, model="gpt-4.1")
    tools = load_tools(["wikipedia", "llm-math"], llm=llm)

    agent = initialize_agent(
        tools,
        llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        return_intermediate_steps=True  # KEY: Get all intermediate steps
    )

    query = "What is the average lifespan of a dog? Multiply the age by 3"

    result = agent.invoke(
        {"input": query},
        config={"callbacks": [langfuse_handler]}
    )

    # Flush to ensure traces are sent to Langfuse
    langfuse_handler.flush()

    # Extract structured data from agent result
    tools_used = []
    reasoning_steps = []

    print('--- intermediate step --- ', result.get("intermediate_steps", []))
    
    # Parse intermediate steps
    for action, observation in result.get("intermediate_steps", []):
        tools_used.append(action.tool)
        reasoning_steps.append(f"Action: {action.tool}, Input: {action.tool_input}, Result: {str(observation)[:100]}")

    # Try to extract numeric result from the final answer
    final_answer = result["output"]
    numeric_result = 0.0

    # Extract numbers from the answer
    numbers = re.findall(r'\d+\.?\d*', final_answer)
    if numbers:
        numeric_result = float(numbers[-1])  # Take the last number as the result

    # Create structured output
    structured_result = AgentAnalysisResult(
        query=query,
        final_answer=final_answer,
        tools_used=list(set(tools_used)),  # Unique tools
        reasoning_steps=reasoning_steps,
        numeric_result=numeric_result
    )

    # Print as JSON
    print("\n" + "=" * 80)
    print("STRUCTURED JSON OUTPUT:")
    print("=" * 80)
    json_output = structured_result.model_dump_json(indent=2)
    print(json_output)
    print("=" * 80)

    # Also return the object and JSON
    return structured_result, json.loads(json_output)


if __name__ == "__main__":
    # Run the structured output version
    structured_obj, json_data = langchain_agent_structured()

    # You can now work with the structured data
    print(f"\n✅ Numeric Result: {json_data['numeric_result']}")
    print(f"✅ Tools Used: {', '.join(json_data['tools_used'])}")

    # Uncomment to run the original versions:
    # langchain_agent()
    # gen_pet_name('dog', 'yellow')



