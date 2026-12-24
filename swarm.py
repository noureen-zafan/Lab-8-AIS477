import re
import sqlite3
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

MAX_ATTEMPTS = 3
analyst_llm = ChatOllama(model="qwen3.5:4b", temperature=0, reasoning=False, num_ctx=8192)
critic_llm = ChatOllama(model="qwen3.5:4b", temperature=0, reasoning=False, num_ctx=8192, num_predict=300)

conn = sqlite3.connect("file:Chinook.db?mode=ro", uri=True)
schema = "\n".join(r[0] for r in conn.execute("SELECT sql FROM sqlite_master WHERE type='table'"))
conn.close()


class State(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    sql: str
    rows: str
    feedback: str
    status: str  # "", "approved" or "rejected"
    attempts: int
    next_step: str


def supervisor(state: State):
    if not state["sql"]:
        step = "Analyst"
    elif not state["status"]:
        step = "Reviewer"
    elif state["status"] == "rejected" and state["attempts"] < MAX_ATTEMPTS:
        step = "Analyst"
    else:
        step = "Reporter"
    print(f"[Supervisor] -> {step}")
    return {"next_step": step}


def analyst(state: State):
    history = "\n".join(m.content[:500] for m in state["messages"] if m.name != "Reviewer")[-3000:]
    prompt = f"""You write SQLite queries.
Schema:
{schema}

Conversation so far:
{history}

Question: {state['question']}
Previous query: {state['sql']}
Reviewer feedback: {state['feedback'][:500]}

Reply with one SELECT query inside ```sql ``` and nothing else."""
    reply = analyst_llm.invoke(prompt).content
    match = re.search(r"```(?:sql)?\s*(.*?)```", reply, re.DOTALL)
    sql = (match.group(1) if match else reply).strip()
    attempts = state["attempts"] + 1
    print(f"[Analyst] attempt {attempts}:\n{sql}")
    return {"sql": sql, "attempts": attempts, "status": "",
            "messages": [AIMessage(content=f"SQL: {sql}", name="Analyst")]}


def reviewer(state: State):
    try:
        # read-only connection, so generated SQL cannot change the database
        conn = sqlite3.connect("file:Chinook.db?mode=ro", uri=True)
        rows = str(conn.execute(state["sql"]).fetchmany(20))
        conn.close()
        verdict = critic_llm.invoke(
            f"""You review SQL results.
Schema:
{schema}
First check every JOIN condition against the foreign keys in the schema. Reject any join on the wrong column.
Question: {state['question']}
Query: {state['sql']}
First rows: {rows}
Approve the query if it reasonably answers the question. Do not reject it for style
or for unlikely edge cases such as missing or duplicate data.
Reply with exactly APPROVED, or REJECTED: and the error in one short sentence."""
        ).content.strip()
        status = "approved" if verdict.upper().startswith("APPROVED") else "rejected"
    except sqlite3.Error as e:
        rows, verdict, status = "", f"SQL error: {e}", "rejected"
    print(f"[Reviewer] {status.upper()}: {verdict}")
    return {"rows": rows, "feedback": verdict, "status": status,
            "messages": [AIMessage(content=f"Review: {verdict}", name="Reviewer")]}


def reporter(state: State):
    if state["status"] == "approved":
        answer = critic_llm.invoke(
            f"""Answer the question in plain English using only these results.
Question: {state['question']}
Query: {state['sql']}
Results: {state['rows']}"""
        ).content
    else:
        answer = f"I could not get a verified answer after {MAX_ATTEMPTS} attempts. Last problem: {state['feedback']}"
    print(f"[Reporter] {answer}")
    return {"messages": [AIMessage(content=answer, name="Reporter")]}


workflow = StateGraph(State)
workflow.add_node("Supervisor", supervisor)
workflow.add_node("Analyst", analyst)
workflow.add_node("Reviewer", reviewer)
workflow.add_node("Reporter", reporter)
workflow.add_edge(START, "Supervisor")
workflow.add_edge("Analyst", "Supervisor")
workflow.add_edge("Reviewer", "Supervisor")
workflow.add_conditional_edges("Supervisor", lambda s: s["next_step"], ["Analyst", "Reviewer", "Reporter"])
workflow.add_edge("Reporter", END)

# pause before Reviewer so a human can check the SQL before it runs
graph = workflow.compile(checkpointer=MemorySaver(), interrupt_before=["Reviewer"])

if __name__ == "__main__":
    with open("architecture.mmd", "w") as f:
        f.write(graph.get_graph().draw_mermaid())
    config = {"configurable": {"thread_id": "1"}}  # same thread = remembers earlier questions

    while True:
        question = input("\nQuestion (or quit): ").strip()
        if question.lower() in ["quit", "exit", ""]:
            break
        graph.invoke({"messages": [HumanMessage(content=question)], "question": question,
                      "sql": "", "rows": "", "feedback": "", "status": "", "attempts": 0}, config)
        while graph.get_state(config).next:
            if input("Run this query? (yes/no): ").strip().lower() != "yes":
                print("Cancelled.")
                break
            graph.invoke(None, config)
