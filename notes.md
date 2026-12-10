
# **LangGraph: Build a Student Assistant from Scratch**



Beginner level

Python project



**Project:** Student Assistant using LangGraph\
**Framework:** LangGraph\
**Language:** Python\
**LLM:** Not required in the first version

## **1. What is LangGraph?**

LangGraph is a Python framework for building stateful, multi-step AI workflows and agents.

Instead of writing one large function that handles everything, we divide the application into smaller functions called nodes and connect them using edges.

Think of it like a flowchart that can execute Python functions.

### **Why do we need LangGraph?**

Imagine building an AI assistant that needs to:

1. Receive a student's question.
2. Understand the question.
3. Decide which process should handle it.
4. Retrieve information or call a tool.
5. Generate an answer.
6. Return the result.

In a normal Python application, we might write many `if-else` conditions.

As the application grows, managing the workflow becomes harder.

LangGraph allows us to represent this process as a graph.

### **Important theoretical concepts**

[Dict in Python - Scaler Topics](https://images.openai.com/static-rsc-4/52vv3x04qwYhARJaf1b7GAwRAsKYAqMz7dYDqF8y_hIj271wuiwWTVfUBh-fkq0aKHColscgjJ6iTbFmXTHYRXbiI44D2UW2YeqBtscs0wEwnxeQdwU3zKtsghLpZLLa-ka37228dhN0VdigmIy-0q04CSS-4sxmeGpzAktAUtY?purpose=inline)

**1. State**

State is the shared data structure that stores information during graph execution.

Example: student question, identified category and generated answer.

[Function Node - Kore ai Docs](https://images.openai.com/static-rsc-4/ZgOZYBnhv7cL-B6aCcomplAdFCvbUsCbtLlMiNTuHrZ4al5j6xILF0S_-Nw9p35IVsCxr9D8-C-1Y4Ftw2Oux6qc3bjwtKzL5yJzga01Maa84ew_Ddlkr20F1TJdIpS55iK0kdibz_dBvAUYG4NN7RPRz1vRKuOipbbtzIsGd-4?purpose=inline)

**2. Node**

A node is a Python function that performs a particular task.

Example: classify a question or generate an answer.

[Forståelse af neurale netværk gennem sparsomme kredsløb | OpenAI](https://images.openai.com/static-rsc-4/g-J03ITJFNsILj3pBrcpjFKiXBtBFmi_eN7fOlrPI99-GSwmQKpa9FtW2hfkmpFRtYGWtzekgpId_WCUfyBh3ID-a3fGhr0nbdkqwNTW9Ze9uiNhsKmTNM2BkOeDIho-sjZqlN1nCM-qeVRB4QDy1Q2MbhaY6GDgnRDsIe2cVd0?purpose=inline)

**3. Edge**

An edge defines the connection between two nodes. It determines what executes next.

[Flowchart Symbols: Included Shapes | ShapeChef](https://images.openai.com/static-rsc-4/YSkeRhn3Xww27JNFG_mLRVLx0c3bwzh1FtW1kG5ND5sv5JQksgA4-eBWB0tMxRln1SgLQafGmmBrT2OPo5eqoceWUs02JAMOOKQCupXKdGdzoL2yZyTDOsvt-Si-mZHwJBCfnLBLBFnv-ctSyUb5Sc9fnQ_qr_uIluBWqqjoxbY?purpose=inline)

**4. Conditional Edge**

A conditional edge selects the next node based on a condition or routing function.

[The Linux Concept Journey — GNU Toolchain | by Shlomi Boutnaru, Ph.D. | Medium](https://images.openai.com/static-rsc-4/tBzycHG5m4UJ3wjV-XPjdOoEpWO76e3NzCwXpKKzuyYlWrJprx22Lx5zL2DlzCXvOPfSzASKyy4CwWIgYs4gsL8WzMNVvEa1V9btDFV5E2HT9GyMwY7ONp2mOzN8MJxdZEIGPEYbUmcimPer0_rfw7oJQdaM136XJ4L57nVrTfo?purpose=inline)

**5. Compile**

Compilation prepares the graph for execution and checks its structure.

[GitHub enters the terminal agent wars with Copilot CLI - DEV Community](https://images.openai.com/static-rsc-4/uRhKx5QlS2OIJ95y_zIBpT38QUb2zd7q3ejaDszLThqsWuA-WQnlW0DIdHamUQm5WTXltIz6hpAOoV9Y2IHDa-VflVMrSb-hBUMY2PP--fnmRZOVZcgboccWSwS4bbSdFEcXePb08uJIW9ZYbjhrbLbVqzroMsASpdr6DBcYmrA?purpose=inline)

**6. Invoke**

`invoke()` starts a graph execution using the input state and returns the resulting state.

## **2. Understand our project architecture**

Our Student Assistant will classify questions into three categories.

**START**

Student enters a question

**CLASSIFIER NODE**

Identifies the question category

**AI NODE**

AI / RAG

**PYTHON NODE**

Programming

**GENERAL NODE**

Other queries

**END**

Return the final answer

The classifier doesn't generate the final response. It only decides which node should handle the question.

## **3. Set up the project**

Create the following directory structure.

```
langgraph_student_assistant/
│
├── main.py
└── requirements.txt
```

### **requirements.txt**

```
# LangGraph provides the graph-based workflow framework.
langgraph
```

Install the dependency:

```
# Install all packages listed in requirements.txt.
pip install -r requirements.txt
```

## **4. Step-by-step implementation**

### **Step 1: Import the required modules**

```
# TypedDict allows us to define the structure of our state.from typing import TypedDict# StateGraph is used to construct the graph.# START represents the entry point.# END represents the exit point.from langgraph.graph import StateGraph, START, END
```

**Theory: What is TypedDict?**

Python dictionaries can contain different types of information.

For example:

```
student = {    "name": "Asha",    "age": 22,    "course": "Biotechnology"}
```

But when building a larger application, we need a predictable structure.

`TypedDict` allows us to define the expected keys and value types of a dictionary.

### **Step 2: Define the state**

```
# StudentState defines the structure of information# that will travel through our LangGraph workflow.class StudentState(TypedDict):    # Stores the original question entered by the student.    question: str    # Stores the category identified by the classifier node.    category: str    # Stores the final answer generated by the selected node.    answer: str
```

**Theory: How does state work?**

Think of state as a shared data container.

When a student enters:

"What is RAG?"

The initial state looks like this:

```
{    "question": "What is RAG?",    "category": "",    "answer": ""}
```

After classification:

```
{    "question": "What is RAG?",    "category": "ai",    "answer": ""}
```

After the AI node executes:

```
{    "question": "What is RAG?",    "category": "ai",    "answer": "RAG stands for Retrieval Augmented Generation..."}
```

Each node reads the state and returns updates to it.

### **Step 3: Create the classifier node**

```
# A node is a Python function that receives the current state# and returns updates to the state.def classify_question(state: StudentState):    # Retrieve the student's question.    # Convert it to lowercase to make classification    # independent of uppercase and lowercase letters.    question = state["question"].lower()    # Identify whether the question is related to Python.    if "python" in question:        # Update the category.        category = "python"    # Identify whether the question is related to AI or RAG.    elif "ai" in question or "rag" in question:        category = "ai"    # If no matching keyword is found, use the general category.    else:        category = "general"    # Print the classification for debugging.    print("Question classified as:", category)    # Return only the field that needs updating.    return {"category": category}
```

**Theory: What makes this a node?**

A node is an ordinary Python function registered with the graph.

A typical LangGraph node:

- Receives the current state.
- Performs a task.
- Returns state updates.

Notice that we return `{"category": category}` rather than manually changing the original state dictionary.

This is the normal state-update pattern in LangGraph.

### **Step 4: Create the response nodes**

We will create three separate nodes.

**A. Python node**

```
# This node handles questions related to Python programming.def python_node(state: StudentState):    # Read the original question if required.    question = state["question"]    # Generate a predefined response.    # Later, we will replace this with an LLM response.    answer = (        "Python is a programming language used for "        "AI, automation, data science and web development."    )    # Return the answer as a state update.    return {"answer": answer}
```

**B. AI node**

```
# This node handles questions related to AI and RAG.def ai_node(state: StudentState):    # Retrieve the question from the shared state.    question = state["question"]    # Generate a predefined response.    answer = (        "RAG stands for Retrieval Augmented Generation. "        "It allows an LLM to retrieve relevant information "        "before generating an answer."    )    # Update the answer field in the state.    return {"answer": answer}
```

**C. General node**

```
# This node handles questions that do not match# the Python or AI categories.def general_node(state: StudentState):    # Provide a default greeting or general response.    answer = (        "Hello! I am your Student Assistant. "        "Ask me about Python, AI or your projects."    )    # Return the response to the graph.    return {"answer": answer}
```

**Teaching point:** These three nodes are independent. They don't need to know how the question was classified. They only need the shared state.

### **Step 5: Create the routing function**

```
# This function decides which node should execute next.# It is a routing function, not a graph node.def route_question(state: StudentState):    # Read the category produced by the classifier node.    category = state["category"]    # Return the name of the Python node when the category is Python.    if category == "python":        return "python"    # Return the name of the AI node when the category is AI.    elif category == "ai":        return "ai"    # Route all remaining questions to the general node.    else:        return "general"
```

**Theory: Normal edge vs conditional edge**

A normal edge always connects one node to another.

Example:

```
builder.add_edge("classifier", "python")
```

A conditional edge chooses the destination based on a function.

Example:

```
builder.add_conditional_edges(    "classifier",    route_question)
```

In our project, we need conditional routing because different questions require different processing.

### **Step 6: Create the graph**

```
# Create a StateGraph using our StudentState schema.# This defines the data structure used by the graph.builder = StateGraph(StudentState)# Register each Python function as a node.# The first argument is the node's name.# The second argument is the function that executes.builder.add_node("classifier", classify_question)builder.add_node("python", python_node)builder.add_node("ai", ai_node)builder.add_node("general", general_node)# Connect START to the classifier node.# Every new graph execution begins with classification.builder.add_edge(START, "classifier")# Add conditional routing.## Arguments:# 1. "classifier": The node after which routing happens.# 2. route_question: The function that selects the destination.# 3. Dictionary: Maps the routing result to the destination node.builder.add_conditional_edges(    "classifier",    route_question,    {        "python": "python",        "ai": "ai",        "general": "general"    })# Connect each response node to END.# Once the selected node finishes, graph execution ends.builder.add_edge("python", END)builder.add_edge("ai", END)builder.add_edge("general", END)
```

**Theory: What is a graph builder?**

`StateGraph` is the graph construction interface.

We register nodes and define how they connect. At this stage, we're describing the workflow, not executing it.

### **Step 7: Compile the graph**

```
# Compile the graph after registering all nodes and edges.# This prepares the workflow for execution.graph = builder.compile()
```

**Why compile?**

Think of it like preparing a Python application before running it.

The graph needs to be constructed and checked before we execute it.

LangGraph also supports more advanced compile-time features, such as checkpointers.

### **Step 8: Invoke the graph**

```
# Run this section only when main.py is executed directly.if __name__ == "__main__":    # Keep accepting questions until the student enters exit.    while True:        # Get input from the student.        question = input("\nStudent: ")        # Stop the application when the student enters exit.        if question.lower() == "exit":            break        # Invoke the graph with the initial state.        result = graph.invoke({            # Original user input.            "question": question,            # These fields are initially empty.            # The graph nodes will update them.            "category": "",            "answer": ""        })        # Display the category identified by the classifier.        print("\nCategory:", result["category"])        # Display the final answer.        print("Assistant:", result["answer"])
```

**Theory: What is invoke()?**

`invoke()` is a graph execution method.

It accepts an initial state, executes the graph according to its connections, and returns the final state.

For this example, it returns a dictionary containing all three fields.

## **5. Complete commented main.py**

This is the consolidated version students should keep in their project.

```
# ==========================================# STUDENT ASSISTANT USING LANGGRAPH# ==========================================# Import TypedDict to define our state structure.from typing import TypedDict# Import LangGraph components.from langgraph.graph import StateGraph, START, END# ==========================================# STEP 1: DEFINE THE STATE# ==========================================# State is the shared data container.# All nodes can read this information.# Nodes return updates to this state.class StudentState(TypedDict):    question: str    category: str    answer: str# ==========================================# STEP 2: CREATE THE CLASSIFIER NODE# ==========================================# This node identifies the category of the question.def classify_question(state: StudentState):    # Read the question and convert it to lowercase.    question = state["question"].lower()
```

## **6. Understand the execution**

Suppose the student enters:

```
Student: What is RAG?
```

The graph execution happens in this order:

| Order | Component  | What happens       |
| ----- | ---------- | ------------------ |
| 1     | START      | Execution begins   |
| 2     | Classifier | Identifies `ai`    |
| 3     | Router     | Selects `ai`       |
| 4     | AI node    | Generates response |
| 5     | END        | Execution finishes |

Expected output:

```
Classified as: ai

Category: ai

Assistant: RAG stands for Retrieval Augmented
Generation. It helps LLMs retrieve relevant
information before generating answers.
```

## **7. Important concepts to explain before moving ahead**

These are the theoretical distinctions students should understand.

| Question                        | Explanation                                                                                 |
| ------------------------------- | ------------------------------------------------------------------------------------------- |
| Is every node an AI agent?      | No. A node can be an ordinary Python function.                                              |
| Does LangGraph require an LLM?  | No. It can execute ordinary Python workflows.                                               |
| Is a routing function a node?   | Not necessarily. In this project it is a separate routing function.                         |
| Is state the same as memory?    | No. State is execution data. Persistent conversation memory requires additional mechanisms. |
| Does compile execute the graph? | No. It prepares the graph.                                                                  |
| Does invoke execute the graph?  | Yes. It runs the workflow.                                                                  |
| Can multiple nodes execute?     | Yes. Graphs can support sequential and parallel execution.                                  |

## **8. Practical assignments**

After students complete the first project, give them these tasks.

1. Add a new `biology_node` for biotechnology questions.
2. Add a `project_node` for project guidance.
3. Modify the classifier to recognise more keywords.
4. Add a node that records the number of questions asked.
5. Add an LLM to generate dynamic answers instead of predefined responses.

## **9. What comes next?**

The next version should introduce an actual LLM.

The architecture will change from:

**Version 1: Rule-based routing**

Student question

Keyword classifier

Predefined response

**Version 2: LLM-powered routing**

Student question

**LLM classifier**

Understands the meaning of the question

Selected specialist node

**LLM-generated answer**

One important distinction: our first version is a rule-based workflow built with LangGraph, not yet an autonomous AI agent.

**Recommended next lesson:** Integrate OpenAI using `ChatOpenAI`, introduce prompts and structured outputs, and let the LLM classify questions instead of relying on keywords. That will give students their first proper LLM-powered LangGraph application.