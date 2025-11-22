from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt.chat_agent_executor import AgentState
from langgraph.types import Command
from langgraph.graph.message import MessagesState
from langgraph.prebuilt import InjectedState, ToolNode, tools_condition
from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from pydantic import BaseModel


###############################################
# Supervisor LLM이 반환하는 구조적 출력 모델
###############################################
class SupervisorOutput(BaseModel):
    # 다음에 실행할 agent 이름 (또는 종료)
    next_agent: Literal["korean_agent", "spanish_agent", "greek_agent", "__end__"]

    # Supervisor가 어떤 이유로 해당 agent를 선택했는지
    reasoning: str


###############################################
# 전체 그래프에서 공유되는 State
###############################################
class AgentsState(MessagesState):
    # 현재 어떤 agent가 응답 중인지
    current_agent: str

    # 이전에 대화를 넘긴 agent
    transfered_by: str

    # Supervisor가 남긴 결정 이유
    reasoning: str


###############################################
# LLM 초기화
###############################################
llm = init_chat_model("openai:gpt-4o")


###############################################################
# 각 언어 상담원을 "Tool"로 만들어내는 함수
###############################################################
# tool_name        → 도구 이름
# tool_description → LLM에게 보여줄 도구 설명(한국어 번역)
# system_prompt    → 그 agent의 역할을 설명하는 시스템 프롬프트
# tools            → agent 내부에서 사용할 도구(여기서는 비어있음)
###############################################################
def make_agent_tool(tool_name, tool_description, system_prompt, tools):

    ###############################################################
    # agent_node: 실제 LLM 호출하여 메시지를 생성하는 노드
    ###############################################################
    def agent_node(state: AgentsState):
        llm_with_tools = llm.bind_tools(tools)
        response = llm_with_tools.invoke(
            f"""
        {system_prompt}

        대화 기록:
        {state["messages"]}
        """
        )
        return {"messages": [response]}

    ###############################################################
    # 개별 agent용 서브그래프 생성
    ###############################################################
    agent_builder = StateGraph(AgentsState)

    agent_builder.add_node("agent", agent_node)

    # ToolNode: LLM이 tool call을 시도했을 때 실행되는 노드
    agent_builder.add_node(
        "tools",
        ToolNode(tools=tools),
    )

    # 실행 순서: START → agent
    agent_builder.add_edge(START, "agent")

    # agent_node 실행 결과에 tool call이 포함된 경우 → tools로 이동
    agent_builder.add_conditional_edges("agent", tools_condition)

    # tool 실행 후 다시 agent로 돌아감 (Tool Loop 구조)
    agent_builder.add_edge("tools", "agent")

    # agent가 한 번 실행되면 END로 종결
    agent_builder.add_edge("agent", END)

    # 이 서브그래프를 "하나의 함수처럼" 호출할 수 있는 실행기 반환
    agent = agent_builder.compile()

    ###############################################################
    # agent를 LangChain tool로 래핑
    ###############################################################
    @tool(
        name_or_callable=tool_name,
        description=tool_description,  # 의미 그대로 한국어 번역 가능
    )
    def agent_tool(state: Annotated[dict, InjectedState]):
        # InjectedState 덕분에 graph state 자동 주입
        result = agent.invoke(state)
        # 마지막 메시지만 반환 → 최종 agent 응답
        return result["messages"][-1].content

    return agent_tool


###############################################################
# 세 개의 언어 agent를 tool 형태로 생성
###############################################################
tools = [
    make_agent_tool(
        tool_name="korean_agent",
        tool_description="사용자가 한국어를 사용할 때 이 도구를 사용하십시오.",
        system_prompt="당신은 한국어만 이해하고 한국어로만 답변하는 고객지원 상담원입니다.",
        tools=[],
    ),
    make_agent_tool(
        tool_name="spanish_agent",
        tool_description="사용자가 스페인어를 사용할 때 이 도구를 사용하십시오.",
        system_prompt="당신은 스페인어만 이해하고 스페인어로만 답변하는 고객지원 상담원입니다.",
        tools=[],
    ),
    make_agent_tool(
        tool_name="greek_agent",
        tool_description="사용자가 그리스어를 사용할 때 이 도구를 사용하십시오.",
        system_prompt="당신은 그리스어만 이해하고 그리스어로만 답변하는 고객지원 상담원입니다.",
        tools=[],
    ),
]


###############################################################
# Supervisor: 어떤 언어 에이전트를 호출해야 하는지 결정하는 노드
###############################################################
def supervisor(state: AgentState):
    # Supervisor도 같은 LLM을 사용하지만, 도구(tool)들을 사용할 수 있음
    llm_with_tools = llm.bind_tools(tools=tools)

    # supervisor는 단순히 messages 전체를 분석하여
    # 어떤 agent tool을 호출해야 할지 판단
    result = llm_with_tools.invoke(state["messages"])

    # supervisor도 메시지를 state에 기록
    return {
        "messages": [result],
    }


###############################################################
# 전체 그래프 조립
###############################################################
graph_builder = StateGraph(AgentsState)

# Supervisor 노드 등록
graph_builder.add_node("supervisor", supervisor)

# 모든 언어 agent tool을 실행하는 ToolNode 등록
graph_builder.add_node("tools", ToolNode(tools=tools))

# 시작은 supervisor
graph_builder.add_edge(START, "supervisor")

# supervisor가 tool call 하면 → tools로 이동
graph_builder.add_conditional_edges("supervisor", tools_condition)

# tool 실행 후 supervisor로 복귀 (루프)
graph_builder.add_edge("tools", "supervisor")

# supervisor가 tool을 호출하지 않으면 → END로 종료
graph_builder.add_edge("supervisor", END)

# 최종 그래프 컴파일
graph = graph_builder.compile()
