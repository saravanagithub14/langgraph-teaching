# ==========================================
# STUDY COACH: A COMPLEX LANGGRAPH APP
# ==========================================
# New ideas compared with main.py (Version 2):
#   1. Tool loop          solver <-> tools
#   2. Human in the loop  approve_plan, take_quiz
#   3. Parallel nodes     several writers run at the same time
#   4. Review loop        reviewer <-> reviser
#   5. Retry loop         grader -> reteach -> quiz_maker

import ast
import operator
import os
from datetime import date
from typing import Annotated, Literal, TypedDict
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# ToolNode runs the tools the LLM asks for.
from langgraph.prebuilt import ToolNode

# interrupt pauses the graph, Command resumes it,
# and Send starts one copy of a node with its own input.
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

MAX_REVISIONS = 2      # How often the reviewer may send a lesson back.
MAX_QUIZ_ATTEMPTS = 2  # How many quizzes a student may take.
PASS_SCORE = 2         # Correct answers needed, out of 3.


# ==========================================
# STEP 1: CONNECT TO THE LLM
# ==========================================

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit(
        "OPENAI_API_KEY is missing.\n"
        "Copy .env.example to .env and paste your OpenAI key into it."
    )

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
    timeout=60,
    # OpenAI recommends its Responses API when a model uses tools.
    use_responses_api=True,
)

STYLE = (
    "The reader is a beginner student. Use simple words and short sentences. "
    "Write plain text without Markdown, because it is shown in a terminal."
)


# Send instructions and text to the LLM and get text back.
def ask_llm(instructions: str, text: str) -> str:
    messages = [SystemMessage(f"{instructions}\n{STYLE}"), HumanMessage(text)]
    return llm.invoke(messages).text


# Same, but the LLM must fill in the given form.
def ask_llm_for(form, instructions: str, text: str):
    messages = [SystemMessage(instructions), HumanMessage(text)]
    return llm.with_structured_output(form).invoke(messages)


# ==========================================
# STEP 2: DEFINE THE STATE
# ==========================================

class CoachState(TypedDict, total=False):
    request: str              # What the student typed.
    route: str                # chat, solve or learn.
    answer: str               # The final text for the student.

    # Used by the tool loop.
    messages: Annotated[list[AnyMessage], add_messages]

    # Used for planning the lesson.
    plan: list[str]
    plan_feedback: str        # Empty when the student approves.

    # Several writers add to this list at the same time.
    # operator.add joins their lists instead of overwriting them.
    sections: Annotated[list[dict], operator.add]

    # Used for writing and reviewing the lesson.
    lesson: str
    review_feedback: str      # Empty when the reviewer is happy.
    revisions: int

    # Used for the quiz.
    quiz: list[dict]
    quiz_reply: str
    score: int
    mistakes: list[str]
    attempts: int


# Each writer receives only its own small task, not the whole state.
class WriterTask(TypedDict):
    request: str
    order: int
    topic: str


# ==========================================
# STEP 3: DEFINE THE FORMS THE LLM FILLS IN
# ==========================================

class Route(BaseModel):
    route: Literal["chat", "solve", "learn"]


class Plan(BaseModel):
    topics: list[str] = Field(
        min_length=2, max_length=4, description="Short topic names, in order."
    )


class Review(BaseModel):
    passed: bool
    feedback: str = Field(description="What to fix. Empty if it passed.")


class QuizQuestion(BaseModel):
    question: str
    option_a: str
    option_b: str
    option_c: str
    correct: Literal["A", "B", "C"]
    explanation: str


class Quiz(BaseModel):
    questions: list[QuizQuestion] = Field(min_length=3, max_length=3)


# ==========================================
# STEP 4: UNDERSTAND THE REQUEST
# ==========================================

def understand(state: CoachState):
    result = ask_llm_for(
        Route,
        "Choose how to handle a student's request.\n"
        "- learn: they want to be taught a topic or be quizzed on it.\n"
        "- solve: they need a calculation, or the days until a date.\n"
        "- chat: greetings and quick questions with a short answer.",
        state["request"],
    )
    return {"route": result.route}


def route_request(state: CoachState):
    return state["route"]


# ==========================================
# STEP 5: THE CHAT BRANCH
# ==========================================

def chat(state: CoachState):
    return {"answer": ask_llm("You are a friendly study coach.", state["request"])}


# ==========================================
# STEP 6: THE SOLVE BRANCH (TOOL LOOP)
# ==========================================

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


# Work out a sum safely. We never use eval() on text from an LLM,
# because eval() can run any Python code.
def work_out(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = work_out(node.left), work_out(node.right)
        if isinstance(node.op, ast.Pow) and (abs(left) > 1000 or abs(right) > 100):
            raise ValueError("that power is too large")
        return OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](work_out(node.operand))
    raise ValueError("only numbers and + - * / ** are allowed")


# The docstring tells the LLM what the tool does and when to use it.
@tool
def calculate(expression: str) -> str:
    """Work out a sum such as '0.18 * 2450'. Allowed: + - * / ** ( )."""
    try:
        return str(work_out(ast.parse(expression, mode="eval").body))
    except Exception as error:
        return f"Could not calculate: {error}"


@tool
def days_until(day: str) -> str:
    """Count the days from today until a date written as YYYY-MM-DD."""
    try:
        today = date.today()
        days = (date.fromisoformat(day) - today).days
        return f"Today is {today}. {days} days until {day}."
    except ValueError as error:
        return f"Could not read that date: {error}"


TOOLS = [calculate, days_until]


# The LLM either asks for a tool or gives the final answer.
def solver(state: CoachState):
    instructions = SystemMessage(
        f"Solve the student's problem and show the steps. Today is {date.today()}. "
        f"Always use a tool for arithmetic and dates. {STYLE}"
    )
    question = HumanMessage(state["request"])
    reply = llm.bind_tools(TOOLS).invoke(
        [instructions, question, *state.get("messages", [])]
    )
    return {"messages": [reply], "answer": reply.text}


def route_solver(state: CoachState):
    if state["messages"][-1].tool_calls:
        return "tools"
    return "done"


# ==========================================
# STEP 7: THE LEARN BRANCH - PLAN THE LESSON
# ==========================================

def planner(state: CoachState):
    text = f"Request: {state['request']}"
    if state.get("plan_feedback"):
        text += f"\nOld plan: {state['plan']}\nThe student wants: {state['plan_feedback']}"

    result = ask_llm_for(
        Plan,
        "Plan a short lesson for a beginner. Use 3 topics unless the student "
        "asks for a different number between 2 and 4. Do not include a recap or "
        "a quiz, because those come later.",
        text,
    )
    return {"plan": result.topics}


# Human in the loop: interrupt() pauses the whole graph here.
# It continues only after the student replies.
def approve_plan(state: CoachState):
    topics = "\n".join(f"  {i}. {topic}" for i, topic in enumerate(state["plan"], 1))
    reply = interrupt(
        f"Here is my lesson plan:\n{topics}\n"
        "Press Enter to accept it, or type what to change: "
    ).strip()

    if reply.lower() in ("", "y", "yes", "ok"):
        reply = ""
    return {"plan_feedback": reply}


# Go back to the planner, or start one writer per topic.
def route_plan(state: CoachState):
    if state["plan_feedback"]:
        return "planner"

    return [
        Send("writer", {"request": state["request"], "order": i, "topic": topic})
        for i, topic in enumerate(state["plan"], 1)
    ]


# ==========================================
# STEP 8: THE LEARN BRANCH - WRITE AND REVIEW
# ==========================================

# Several copies of this node run in parallel.
def writer(task: WriterTask):
    text = ask_llm(
        "Write one section of a lesson in at most 80 words, with one example. "
        "Do not write a heading.",
        f"Lesson request: {task['request']}\nThis section: {task['topic']}",
    )
    section = {"order": task["order"], "topic": task["topic"], "text": text}
    return {"sections": [section]}


# LangGraph waits for every writer before it runs this node.
# Writers can finish in any order, so we sort the sections.
def combine(state: CoachState):
    sections = sorted(state["sections"], key=lambda section: section["order"])
    lesson = "\n\n".join(
        f"{s['order']}. {s['topic']}\n{s['text']}" for s in sections
    )
    return {"lesson": lesson, "revisions": 0, "attempts": 0}


def reviewer(state: CoachState):
    result = ask_llm_for(
        Review,
        "Review a lesson for a beginner. Fail it only for a factual mistake, an "
        "unexplained technical word, or sections that contradict or repeat each other.",
        f"Request: {state['request']}\n\nLesson:\n{state['lesson']}",
    )
    return {"review_feedback": "" if result.passed else result.feedback}


def route_review(state: CoachState):
    # The limit stops the loop from running forever.
    if state["review_feedback"] and state["revisions"] < MAX_REVISIONS:
        return "revise"
    return "pass"


def reviser(state: CoachState):
    lesson = ask_llm(
        "Fix the lesson using the feedback. Keep the numbered headings and length.",
        f"Lesson:\n{state['lesson']}\n\nFeedback:\n{state['review_feedback']}",
    )
    return {"lesson": lesson, "revisions": state["revisions"] + 1}


# ==========================================
# STEP 9: THE LEARN BRANCH - QUIZ AND RETEACH
# ==========================================

def quiz_maker(state: CoachState):
    result = ask_llm_for(
        Quiz,
        "Write 3 multiple-choice questions that can be answered from the lesson. "
        "Each has exactly one correct option. Vary which letter is correct.",
        state["lesson"],
    )
    # Store plain dictionaries, which are easy to save in a checkpoint.
    return {"quiz": [question.model_dump() for question in result.questions]}


# The second human-in-the-loop pause.
def take_quiz(state: CoachState):
    questions = "\n\n".join(
        f"Q{i}. {q['question']}\n"
        f"   A) {q['option_a']}\n   B) {q['option_b']}\n   C) {q['option_c']}"
        for i, q in enumerate(state["quiz"], 1)
    )
    reply = interrupt(
        f"LESSON\n\n{state['lesson']}\n\nQUIZ\n\n{questions}\n\n"
        "Type your 3 answers, for example A B C: "
    )
    return {"quiz_reply": reply}


# Not every node needs an LLM. Plain Python is faster,
# cheaper and always right for marking letters.
def grader(state: CoachState):
    letters = [c for c in state["quiz_reply"].upper() if c in "ABC"]
    letters += [""] * 3  # Missing answers count as wrong.

    mistakes = [
        f"{q['question']} Correct answer: {q['correct']}. {q['explanation']}"
        for q, letter in zip(state["quiz"], letters)
        if letter != q["correct"]
    ]
    return {
        "score": len(state["quiz"]) - len(mistakes),
        "mistakes": mistakes,
        "attempts": state["attempts"] + 1,
    }


def route_grade(state: CoachState):
    if state["score"] < PASS_SCORE and state["attempts"] < MAX_QUIZ_ATTEMPTS:
        return "reteach"
    return "finish"


def reteach(state: CoachState):
    mistakes = "\n".join(state["mistakes"])
    lesson = ask_llm(
        "The student got these quiz questions wrong. Explain the ideas again in "
        "a new way, with an everyday comparison, in at most 150 words.",
        f"Mistakes:\n{mistakes}\n\nOriginal lesson:\n{state['lesson']}",
    )
    return {"lesson": lesson}


def finish(state: CoachState):
    total = len(state["quiz"])
    answer = f"You scored {state['score']} out of {total}. "
    answer += "Well done!" if state["score"] >= PASS_SCORE else "Keep practising!"

    if state["mistakes"]:
        answer += "\n\nReview these:\n" + "\n".join(f"- {m}" for m in state["mistakes"])
    return {"answer": answer}


# ==========================================
# STEP 10: CREATE THE GRAPH
# ==========================================

builder = StateGraph(CoachState)

builder.add_node("understand", understand)
builder.add_node("chat", chat)
builder.add_node("solver", solver)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_node("planner", planner)
builder.add_node("approve_plan", approve_plan)
builder.add_node("writer", writer)
builder.add_node("combine", combine)
builder.add_node("reviewer", reviewer)
builder.add_node("reviser", reviser)
builder.add_node("quiz_maker", quiz_maker)
builder.add_node("take_quiz", take_quiz)
builder.add_node("grader", grader)
builder.add_node("reteach", reteach)
builder.add_node("finish", finish)

# Choose one of three branches.
builder.add_edge(START, "understand")
builder.add_conditional_edges(
    "understand",
    route_request,
    {"chat": "chat", "solve": "solver", "learn": "planner"},
)

# Chat branch.
builder.add_edge("chat", END)

# Solve branch: loop until no more tools are needed.
builder.add_conditional_edges("solver", route_solver, {"tools": "tools", "done": END})
builder.add_edge("tools", "solver")

# Learn branch: plan, then fan out to the writers.
# The list names every node that route_plan can choose.
builder.add_edge("planner", "approve_plan")
builder.add_conditional_edges("approve_plan", route_plan, ["planner", "writer"])

# Fan in: all the writers meet at combine.
builder.add_edge("writer", "combine")
builder.add_edge("combine", "reviewer")

# Review loop.
builder.add_conditional_edges(
    "reviewer", route_review, {"revise": "reviser", "pass": "quiz_maker"}
)
builder.add_edge("reviser", "reviewer")

# Quiz and retry loop.
builder.add_edge("quiz_maker", "take_quiz")
builder.add_edge("take_quiz", "grader")
builder.add_conditional_edges(
    "grader", route_grade, {"reteach": "reteach", "finish": "finish"}
)
builder.add_edge("reteach", "quiz_maker")
builder.add_edge("finish", END)

# interrupt() needs a checkpointer, because the paused state must be saved.
graph = builder.compile(checkpointer=InMemorySaver())


# ==========================================
# STEP 11: RUN THE GRAPH
# ==========================================

# Run until the graph ends or pauses, printing each node as it finishes.
# Returns the question to ask the student, or None when the graph has ended.
def run(graph_input, config):
    question = None
    for update in graph.stream(graph_input, config, stream_mode="updates"):
        for node, value in update.items():
            if node == "__interrupt__":
                question = value[0].value
            else:
                print(f"  [{node}]")
    return question


if __name__ == "__main__":
    print("Study Coach is ready. Type 'exit' to stop.")
    print("Try: teach me photosynthesis | what is 18% of 2450? | hi")

    while True:
        request = input("\nStudent: ").strip()

        if request.lower() == "exit":
            break
        if not request:
            continue

        # A new thread_id gives every request a clean state.
        config = {"configurable": {"thread_id": str(uuid4())}}

        try:
            question = run({"request": request}, config)

            # Each time the graph pauses, ask the student and resume it.
            while question is not None:
                reply = input(f"\n{question}")
                question = run(Command(resume=reply), config)

            print("\nCoach:", graph.get_state(config).values["answer"])
        except Exception as error:
            print("\nSorry, something went wrong:", error)
