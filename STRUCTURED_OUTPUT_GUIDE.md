# Structured JSON Output from LangChain Agents

## Quick Answer: YES, you can get structured JSON output!

This guide shows you how to get structured JSON responses from your LangChain agents instead of plain text.

## Working Example (Already in langchain_helper.py)

Your `langchain_helper.py` now has a `langchain_agent_structured()` function that returns JSON:

```python
python langchain_helper.py
```

Output:
```json
{
  "query": "What is the average lifespan of a dog? Multiply the age by 3",
  "final_answer": "The average lifespan of a dog is about 12 years. Multiplied by 3, that equals 36.",
  "tools_used": ["wikipedia", "Calculator"],
  "reasoning_steps": [
    "Action: wikipedia, Input: average lifespan of a dog, Result: Page: Aging in dogs...",
    "Action: Calculator, Input: 12 * 3, Result: Answer: 36"
  ],
  "numeric_result": 36.0
}
```

## How It Works

### 1. Define Your Schema with Pydantic

```python
from pydantic import BaseModel, Field
from typing import List

class AgentAnalysisResult(BaseModel):
    """Define what you want in the JSON output"""
    query: str = Field(description="The original query")
    final_answer: str = Field(description="The agent's final answer")
    tools_used: List[str] = Field(description="Tools the agent used")
    reasoning_steps: List[str] = Field(description="Agent's reasoning steps")
    numeric_result: float = Field(default=0.0, description="Numeric result")
```

### 2. Get Intermediate Steps from Agent

**KEY:** Use `return_intermediate_steps=True` when creating the agent:

```python
agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    return_intermediate_steps=True  # ← THIS IS CRITICAL!
)
```

### 3. Extract and Structure the Data

```python
result = agent.invoke({"input": query})

# Extract tools used and reasoning
tools_used = []
reasoning_steps = []

for action, observation in result.get("intermediate_steps", []):
    tools_used.append(action.tool)
    reasoning_steps.append(
        f"Action: {action.tool}, Input: {action.tool_input}, Result: {observation}"
    )

# Create structured output
structured_result = AgentAnalysisResult(
    query=query,
    final_answer=result["output"],
    tools_used=list(set(tools_used)),
    reasoning_steps=reasoning_steps,
    numeric_result=extract_number(result["output"])
)

# Convert to JSON
json_output = structured_result.model_dump_json(indent=2)
```

## What You Get in the JSON

### 1. **query** - The original question
```json
"query": "What is the average lifespan of a dog? Multiply the age by 3"
```

### 2. **final_answer** - The agent's complete answer
```json
"final_answer": "The average lifespan of a dog is about 12 years. Multiplied by 3, that equals 36."
```

### 3. **tools_used** - Which tools were called
```json
"tools_used": ["wikipedia", "Calculator"]
```

### 4. **reasoning_steps** - Complete trace of what the agent did
```json
"reasoning_steps": [
  "Action: wikipedia, Input: average lifespan of a dog, Result: Page: Aging in dogs...",
  "Action: Calculator, Input: 12 * 3, Result: Answer: 36"
]
```

### 5. **numeric_result** - Extracted numeric value
```json
"numeric_result": 36.0
```

## Alternative Methods

### Method 1: with_structured_output() - For Direct LLM Calls

Best for when you're NOT using an agent, just direct LLM calls:

```python
from pydantic import BaseModel

class Answer(BaseModel):
    result: float
    explanation: str

llm = ChatOpenAI(model="gpt-4")
structured_llm = llm.with_structured_output(Answer)

result = structured_llm.invoke("What is 25 * 4?")
# result is an Answer object with .result and .explanation
```

### Method 2: Post-Process Any Agent Response

You can always wrap any agent call and structure the output:

```python
def run_agent_structured(query):
    result = agent.invoke({"input": query})

    return {
        "query": query,
        "answer": result["output"],
        "success": True,
        "timestamp": datetime.now().isoformat()
    }
```

## Use Cases

### API Endpoint Response
```python
@app.post("/analyze")
def analyze(query: str):
    structured_obj, json_data = langchain_agent_structured()
    return JSONResponse(json_data)
```

### Database Storage
```python
structured_obj, json_data = langchain_agent_structured()

# Save to database
db.results.insert_one({
    "query": json_data["query"],
    "result": json_data["numeric_result"],
    "tools": json_data["tools_used"],
    "timestamp": datetime.now()
})
```

### Frontend Display
```python
# React/Vue can easily consume this
{
  "query": "...",
  "result": 36.0,
  "confidence": "high",
  "sources": ["wikipedia"]
}
```

## Key Takeaways

✅ **YES**, you can get structured JSON from agents

✅ Use `return_intermediate_steps=True` to get all agent actions

✅ Use Pydantic models to define your schema

✅ Post-process the agent result into your desired format

✅ The structured output is type-safe and validated

✅ Perfect for APIs, databases, and frontend applications

## Examples in This Project

1. **langchain_helper.py** - Working example with `langchain_agent_structured()`
2. **structured_output_examples.py** - Comprehensive examples of all methods
3. **understand_agent_parsing.py** - Understanding how agents work internally

## Running the Examples

```bash
# Run the structured agent
python langchain_helper.py

# See all structured output methods
python structured_output_examples.py

# Understand agent internals
python understand_agent_parsing.py
```

## Next Steps

- ✅ Your agent now returns structured JSON
- ✅ You can see each tool call and reasoning step
- ✅ The data is ready for APIs, databases, or frontends
- ✅ All traces are visible in Langfuse

Happy coding! 🎉
