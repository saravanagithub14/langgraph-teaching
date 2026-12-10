# Class script: from a simple graph to Study Coach

| Part | Minutes | What you do | Students learn |
|---|---|---|---|
| 1. Simple `main.py` | 25 | Type it live | State, node, edge, compile, invoke |
| 2. Version 1 | 40 | Type it live | Classifier, router, conditional edges |
| Break | 10 | | |
| 3. Bridge: add an LLM | 20 | Run and read `main.py` | Structured output, prompts, memory |
| 4. Study Coach | 45 | Run, read, add a tool | Tools, pauses, parallel nodes, loops |
| Wrap-up | 10 | Quick questions | |

The times are estimates and add up to 2 hours 30 minutes. For two classes, stop at the break.

**How to read this script:** lines in a quote block are for you to say. **Ask** lines have the answer in brackets.

> [!NOTE]
> In Parts 1 and 2 you type a new file, `class_demo/main.py`. Don't mix it up with `langgraph_student_assistant/main.py`, which is the LLM version used in Part 3.

## Before class

1. Open PowerShell and run this. Keep the window open, because the rest of the script uses `$py`.

   ```powershell
   cd "d:\Repositories\langgraph teaching"
   $py = "$PWD\langgraph_student_assistant\.venv\Scripts\python.exe"
   mkdir class_demo -Force
   ```

2. Open the maps: `start visualization\index.html`
3. Test your key: run `& $py langgraph_student_assistant\main.py`, ask one question, then type `exit`.
4. **Close `.env` in your editor, so your API key never appears on the projector.**
5. Give students `main_v1.py`, `main.py`, `study_coach.py`, `requirements.txt`, `.env.example` and `visualization/index.html`. Never share `.env`.

Students set up once, in the folder that holds those files:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
mkdir class_demo
```

They type their code in `class_demo/main.py` and run it with `.venv\Scripts\python class_demo\main.py`. Only Parts 3 and 4 need an OpenAI key, and you can demo those yourself.

---

## Part 1: Simple main.py (25 minutes)

**Goal:** build the smallest graph that works.

### 1.1 Start with the destination (5 min)

Show the **Study Coach** map. Click **Learn: all goes well** and let it play.

> This app plans a lesson, writes it, checks its own work and gives you a quiz. It looks complicated, but it's only boxes and arrows. Today we start with one box and build up to this.

> LangGraph lets us write a program as a flowchart. Each box is a Python function, and each arrow says what runs next.

### 1.2 Type it together (12 min)

Create `class_demo/main.py`. Type one block at a time.

**Block 1: the state**

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class StudentState(TypedDict):
    question: str
    answer: str
```

> State is a form that travels through the graph. Every box can read it and fill in part of it. Our form has two lines: question and answer.

**Block 2: the node**

```python
def general_node(state: StudentState):
    return {"answer": "Hello! You asked: " + state["question"]}
```

> A node is a normal Python function. It reads the form and returns only the part it wants to change.

**Ask:** Where is the AI here? *(Nowhere. LangGraph doesn't need AI.)*

**Block 3: the graph**

```python
builder = StateGraph(StudentState)
builder.add_node("general", general_node)
builder.add_edge(START, "general")
builder.add_edge("general", END)
graph = builder.compile()
```

> `add_node` draws a box. `add_edge` draws an arrow. `compile` checks the drawing and gets it ready. Nothing has run yet.

**Block 4: run it**

```python
result = graph.invoke({"question": "Hi there"})
print(result)
```

> `invoke` drops our form in at START and gives it back at END.

Run it:

```powershell
& $py class_demo\main.py
```

```
{'question': 'Hi there', 'answer': 'Hello! You asked: Hi there'}
```

**Ask:** Our node returned only `answer`. Why is `question` still there? *(LangGraph merges the update into the state.)*

### 1.3 Break it on purpose (6 min)

> Good programmers aren't scared of errors. Let's cause some.

Make one change, ask for a guess, run it, then undo it.

| Change | What happens |
|---|---|
| Node returns `"Hello"` instead of a dictionary | `Expected dict, got Hello` |
| `add_edge("generl", END)` | `Found edge starting at unknown node 'generl'` |
| Delete the `add_edge(START, ...)` line | `Graph must have an entrypoint` |
| Node returns `{"anser": ...}` | **No error, and the answer is missing** |

> The last one is the dangerous one. If an answer ever disappears, check the spelling of your keys first.

### 1.4 Check (2 min)

**Ask:** Which line runs the graph, `compile` or `invoke`? *(`invoke`)*

---

## Part 2: Version 1 (40 minutes)

**Goal:** send each question to the right node.

### 2.1 Why we need a choice (3 min)

> Our app gives everyone the same reply. A school office doesn't work like that. The person at the front desk listens to you and sends you to the right room. We need a front desk.

Draw this on the board:

```
                   +--> python ---+
START -> classifier+--> ai -------+-> END
                   +--> general --+
```

### 2.2 Type it together (20 min)

Keep the two import lines and replace everything below them.

**Block 1: add a line to the form**

```python
class StudentState(TypedDict):
    question: str
    category: str
    answer: str
```

**Block 2: the classifier**

```python
def classify_question(state: StudentState):
    question = state["question"].lower()
    if "python" in question:
        category = "python"
    elif "ai" in question or "rag" in question:
        category = "ai"
    else:
        category = "general"
    print("Question classified as:", category)
    return {"category": category}
```

> This is the front desk. It doesn't answer the question. It only writes down which room to go to.

**Ask:** Why do we use `.lower()`? *(So that Python, python and PYTHON all match.)*

**Block 3: three rooms**

```python
def python_node(state: StudentState):
    return {"answer": "Python is a programming language."}

def ai_node(state: StudentState):
    return {"answer": "RAG stands for Retrieval Augmented Generation."}

def general_node(state: StudentState):
    return {"answer": "Hello! Ask me about Python or AI."}
```

**Block 4: the router**

```python
def route_question(state: StudentState):
    return state["category"]
```

> The classifier writes the category. The router reads it and says where to go. The router isn't a node: it changes nothing in the form.

**Block 5: the graph**

```python
builder = StateGraph(StudentState)
builder.add_node("classifier", classify_question)
builder.add_node("python", python_node)
builder.add_node("ai", ai_node)
builder.add_node("general", general_node)

builder.add_edge(START, "classifier")
builder.add_conditional_edges(
    "classifier",
    route_question,
    {"python": "python", "ai": "ai", "general": "general"},
)
builder.add_edge("python", END)
builder.add_edge("ai", END)
builder.add_edge("general", END)
graph = builder.compile()
```

> A normal edge always goes to the same place. A conditional edge has three parts: where we are, who decides, and the possible destinations.

**Block 6: keep asking**

```python
while True:
    question = input("\nStudent: ")
    if question.lower() == "exit":
        break
    result = graph.invoke({"question": question})
    print("Assistant:", result["answer"])
```

### 2.3 Run it (5 min)

```powershell
& $py class_demo\main.py
```

Ask `What is RAG?`, `What is Python?` and `Hi there`. They go to `ai`, `python` and `general`.

### 2.4 The surprise (8 min)

**Ask:** Where will `Explain photosynthesis` go? Vote before you run it. *(Most will say general. It goes to `ai`.)*

Let them hunt for the reason. If they get stuck, write **expl-AI-n** on the board.

> The program found the letters "ai" inside "explain". It matches letters. It doesn't understand meaning.

Now try `What is a for loop?` It goes to `general`, although it's about Python.

**Ask:** Could we fix this by adding more keywords? *(A little, but we can never list every word.)*

Show the same question on the **Versions 1 and 2** map.

### 2.5 Compare (4 min)

Open `main_v1.py`.

> This is what you just built, with more comments. Keep it as your reference.

**Break: 10 minutes**

---

## Part 3: Bridge to an LLM (20 minutes)

**Goal:** keep the same graph and put a smarter brain inside the nodes.

### 3.1 See the difference (6 min)

```powershell
& $py langgraph_student_assistant\main.py
```

Ask these in order:

| Ask | Goes to | Point out |
|---|---|---|
| `Explain photosynthesis` | `general` | The surprise is fixed |
| `What is a for loop?` | `python` | There is no keyword in it, only meaning |
| `Give me an example` | `python` | It remembered the last question |

### 3.2 Three changes in the code (12 min)

Open `langgraph_student_assistant/main.py`. Read it with students; don't type it.

**Change 1: the LLM chooses the category** (line 97)

```python
class QuestionCategory(BaseModel):
    category: Literal["python", "ai", "general"]
```

> An LLM likes to chat. We need one exact word. So we hand it a form with three tick boxes. That's called structured output.

**Change 2: the LLM writes the answer** (line 155)

> The three rooms now have the same brain with different instructions. One is told "you are a Python tutor", another "you are an AI tutor". Those instructions are called prompts.

**Change 3: memory** (lines 68 and 234)

> `history` keeps old messages. The checkpointer saves the form between questions. Without it, "give me an example" means nothing.

### 3.3 The big idea (2 min)

Scroll to line 199.

**Ask:** What changed in the graph itself? *(Almost nothing: the same boxes and arrows. Only `compile` gained a checkpointer.)*

> Remember this: the graph is the plan, and the nodes do the work. You can improve one without rebuilding the other.

---

## Part 4: Study Coach (45 minutes)

**Goal:** read a real graph and change it.

### 4.1 Read the map (6 min)

Show the Study Coach **Whole map**.

> Blue calls the LLM. White is plain Python. Yellow waits for you. Red goes back, so it's a loop.

**Ask:**
- How many loops can you find? *(Four: tools, plan changes, review, retry.)*
- Which nodes wait for a person? *(`approve_plan` and `take_quiz`)*
- Why doesn't `grader` use an LLM? *(Python marks letters perfectly, for free.)*

### 4.2 Run the tool loop (6 min)

```powershell
& $py langgraph_student_assistant\study_coach.py
```

Ask `What is 18% of 2450?` Students follow the printed names on the map:

```
[understand]  [solver]  [tools]  [solver]
```

> LLMs can slip up on arithmetic, so we gave this one a calculator. The LLM asks for the tool, Python does the sum, and the LLM reads the result.

Show `route_solver` (line 242): if the LLM asked for a tool, go to `tools`; if not, finish.

### 4.3 Run a full lesson (15 min)

Type `Teach me photosynthesis`. Use each wait to talk about the next idea.

| When | You type | Say | Show |
|---|---|---|---|
| The plan appears | `Make it simpler, only 2 topics` | "The graph has stopped and is waiting for me. This is a human in the loop." | Line 269, `interrupt` |
| The new plan appears | Press Enter | "I approve, so it moves on." | |
| `[writer]` prints more than once | | "Two writers worked at the same time, one per topic." | Line 282, `Send` |
| `[reviewer]` prints | | "One LLM call is checking another's work." | Line 327, `route_review` |
| The quiz appears | Three **wrong** answers | "Let's see what happens when a student fails." | Line 364, `interrupt` |
| `[reteach]` prints | | "It explains again in a new way and makes a new quiz." | Line 389, `route_grade` |
| The second quiz appears | Let the class answer | | |

**Ask:** The review loop could go on forever. What stops it? *(`MAX_REVISIONS`, line 34.)*

> Every loop you write needs a way out.

If `[reviser]` never prints, the lesson passed first time. Show the loop on the map instead: **Learn: with setbacks**, step 9. There the reviewer catches a real mistake about leaves and roots.

> [!TIP]
> The right answers are very often A, B, C, so avoid those when you want to fail. Fixing this is the homework challenge.

### 4.4 Students add a tool (15 min)

> You're going to give Study Coach a new skill: counting words.

Students do this in `study_coach.py`. Without a key, they work in pairs or tell you what to type.

1. Find `TOOLS = [calculate, days_until]` (line 226). Add this above it:

   ```python
   @tool
   def count_words(text: str) -> str:
       """Count the words in a piece of text."""
       return str(len(text.split()))
   ```

2. Add it to the list:

   ```python
   TOOLS = [calculate, days_until, count_words]
   ```

3. Tell the front desk about it. In `understand` (line 152), change the `solve` line to:

   ```python
   "- solve: they need a calculation, the days until a date, or a word count.\n"
   ```

4. Run it and ask:

   ```
   Count the words: LangGraph makes building agents much easier to understand
   ```

It should print `[tools]` and answer **8**.

**Ask:** We never told the LLM *when* to call `count_words`. How did it know? *(It read the description in triple quotes.)*

**Ask:** Did we change the graph? *(No. The `tools` node runs any tool in the list.)*

### 4.5 Close (3 min)

Show the Whole map again.

> Two hours ago this looked impossible. Now you can read every box and arrow on it.

---

## Wrap-up (10 minutes)

Students answer in pairs, then you check together.

| Question | Answer |
|---|---|
| Is every node an AI agent? | No. A node can be plain Python. |
| What does a node return? | A dictionary with only the fields it changes. |
| What's the difference between an edge and a conditional edge? | An edge always goes to one place. A conditional edge chooses. |
| Is state the same as memory? | No. State lasts for one run. A checkpointer saves it. |
| Does `compile` run the graph? | No. `invoke` runs it. |
| When would you use plain Python instead of an LLM? | When there's one exact right answer, like marking a quiz. |

### Homework

Use `main_v1.py`, so no key is needed.

1. Add a `biology_node`.
2. Add a `project_node` for project guidance.
3. Fix the "explain" bug. *Hint: compare whole words with `question.replace("?", "").split()`.*
4. Add a node that counts the questions asked. *Hint: the state starts fresh each time, so you need a checkpointer, as in `main.py`.*

**Challenge:** in Study Coach, shuffle the quiz options so the right answers aren't so often A, B, C.

---

## If something goes wrong

| Problem | What to do |
|---|---|
| `OPENAI_API_KEY is missing` | Copy `.env.example` to `.env` and paste in the key. Turn the projector off first. |
| `No module named 'langgraph'` | Wrong Python. Use `& $py` (students: `.venv\Scripts\python`). |
| `$py` isn't recognised | You opened a new window. Run step 1 of "Before class" again. |
| `Sorry, I could not answer that` or `Sorry, something went wrong` | Read the message: usually the internet, the key or no credit left. |
| No internet | Teach Parts 3 and 4 from the maps. They contain recorded runs. |
| Running late | Skip 4.4 and set it as homework. |
