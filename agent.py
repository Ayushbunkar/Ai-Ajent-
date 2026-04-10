from dotenv import load_dotenv
import os
import json
import requests
from typing import Any

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from tavily import TavilyClient

load_dotenv()

# =========================
# Weather Tool
# =========================

@tool
def get_weather(city: str) -> str:
    """Get current weather of a city in India"""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={api_key}&units=metric"

    response = requests.get(url)
    data = response.json()

    if str(data.get("cod")) != "200":
        return f"Error: {data.get('message', 'Could not fetch weather')}"

    return json.dumps({
        "city": city,
        "description": data["weather"][0]["description"],
        "temp": data["main"]["temp"],
        "feels_like": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "wind_speed": data["wind"]["speed"]
    })


# =========================
# News Tool
# =========================

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def get_news(city: str) -> str:
    """Get latest news about a city"""
    response = tavily_client.search(
        query=f"latest news in {city}",
        search_depth="basic",
        max_results=3
    )

    results = response.get("results", [])

    if not results:
        return f"No news found for {city}"

    news_list = []
    for r in results:
        news_list.append({
            "title": r.get("title", "No title"),
            "url": r.get("url", ""),
            "snippet": r.get("content", "")[:150]
        })

    return json.dumps({"city": city, "news": news_list})


# =========================
# Agent Setup
# =========================

TOOLS = [get_weather, get_news]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

SYSTEM_PROMPT = SystemMessage(content="""You are a helpful and friendly city assistant for Indian cities.
You can fetch live weather and latest news for any city using the available tools.
Always be concise, warm, and informative. Summarize tool results in a friendly conversational way.
Use the tools whenever asked about weather or news. For general questions, respond naturally.""")

llm = ChatMistralAI(model="mistral-small-2506")
llm_with_tools = llm.bind_tools(TOOLS)


# =========================
# Tool Call Loop
# =========================

def run_agent(user_message: str, history: list = None, approved_tools: list = None) -> dict:
    """
    Run the agent with a full tool-calling loop.

    Args:
        user_message:   The user's input string.
        history:        List of past messages [{"role": "user"/"assistant", "content": "..."}]
        approved_tools: List of tool names approved to run. None = allow all. [] = deny all.

    Returns:
        dict with keys:
            - reply (str): Final assistant response
            - tool_calls (list): All tool calls made with name, args, result, approved
    """
    if history is None:
        history = []
    if approved_tools is None:
        approved_tools = list(TOOLS_BY_NAME.keys())

    messages = [SYSTEM_PROMPT]

    for h in history:
        if h["role"] == "user":
            messages.append(HumanMessage(content=h["content"]))
        elif h["role"] == "assistant":
            messages.append(AIMessage(content=h["content"]))

    messages.append(HumanMessage(content=user_message))

    tool_calls_log = []
    max_iterations = 6

    for _ in range(max_iterations):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            break

        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_id   = tc["id"]
            is_approved = tool_name in approved_tools

            if is_approved:
                tool_fn = TOOLS_BY_NAME.get(tool_name)
                if tool_fn:
                    result = tool_fn.invoke(tool_args)
                else:
                    result = f"Tool '{tool_name}' not found."
            else:
                result = "Tool call denied by user."

            tool_calls_log.append({
                "name":     tool_name,
                "args":     tool_args,
                "result":   result,
                "approved": is_approved
            })

            messages.append(ToolMessage(
                content=str(result),
                tool_call_id=tool_id
            ))

    final_reply = ""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and m.content:
            final_reply = m.content
            break

    return {
        "reply":      final_reply,
        "tool_calls": tool_calls_log
    }


def peek_tools(user_message: str, history: list = None) -> list:
    """
    Do a single LLM call to see which tools the agent wants to call,
    without actually executing them.

    Returns list of {"name": ..., "args": ...} or empty list if no tools needed.
    """
    if history is None:
        history = []

    messages = [SYSTEM_PROMPT]

    for h in history:
        if h["role"] == "user":
            messages.append(HumanMessage(content=h["content"]))
        elif h["role"] == "assistant":
            messages.append(AIMessage(content=h["content"]))

    messages.append(HumanMessage(content=user_message))

    response = llm_with_tools.invoke(messages)

    if not response.tool_calls:
        return []

    return [{"name": tc["name"], "args": tc["args"]} for tc in response.tool_calls]


class CityAgentRunner:
    def __init__(self, enable_approval: bool = True):
        self.enable_approval = enable_approval

    def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_input = payload.get("input", "")
        chat_history = payload.get("chat_history", [])

        if not user_input:
            return {"output": "Please provide an input message.", "tool_calls": []}

        approved_tools = list(TOOLS_BY_NAME.keys())

        if self.enable_approval:
            requested_tools = peek_tools(user_input, history=chat_history)
            approved_tools = []

            for tc in requested_tools:
                tool_name = tc["name"]
                tool_args = tc["args"]
                answer = input(
                    f"Approve tool '{tool_name}' with args {tool_args}? (y/n): "
                ).strip().lower()
                if answer in {"y", "yes"}:
                    approved_tools.append(tool_name)

            if requested_tools and not approved_tools:
                raise PermissionError("All requested tool calls were denied.")

        result = run_agent(
            user_input,
            history=chat_history,
            approved_tools=approved_tools,
        )

        return {
            "output": result["reply"],
            "tool_calls": result["tool_calls"],
        }


def build_agent(enable_approval: bool = True) -> CityAgentRunner:
    return CityAgentRunner(enable_approval=enable_approval)


# =========================
# Quick Terminal Test
# =========================

if __name__ == "__main__":
    print("City Agent — terminal test mode")
    print("Type 'exit' to quit\n")

    chat_history = []

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break
        if not user_input:
            continue

        result = run_agent(user_input, history=chat_history)

        print(f"\nBot: {result['reply']}")

        if result["tool_calls"]:
            print("\n[Tools used]")
            for tc in result["tool_calls"]:
                status = "OK" if tc["approved"] else "DENIED"
                print(f"  {tc['name']}({tc['args']}) -> {status}")

        print()

        chat_history.append({"role": "user",      "content": user_input})
        chat_history.append({"role": "assistant",  "content": result["reply"]})