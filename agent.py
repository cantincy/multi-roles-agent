from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.constants import END, START
from langgraph.graph import StateGraph

from config import Config
from prompt import YING_SYSTEM_PROMPT, YI_MASTER_SYSTEM_PROMPT
from state import AgentState, Role


class Model:
    def __init__(self, system_prompt):
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", "{input}"),
            ]
        )

        self.llm = ChatOpenAI(
            model=Config.OPENAI_MODEL_NAME,
            openai_api_base=Config.OPENAI_API_BASE,
            openai_api_key=Config.OPENAI_API_KEY
        )

        self.model = prompt | self.llm

    def invoke(self, query):
        response = self.model.invoke({"input": query})
        return response


class Agent:
    def __init__(self, memory_path):
        self.embedding_function = ZhipuAIEmbeddings(
            api_key=Config.ZHIPUAI_API_KEY,
            model=Config.ZHIPUAI_MODEL
        )

        self.vector_store = Chroma(
            persist_directory=memory_path,
            embedding_function=self.embedding_function
        )

        self.ying_model = Model(YING_SYSTEM_PROMPT)

        self.yi_model = Model(YI_MASTER_SYSTEM_PROMPT)

        def retrieve_memory(state: AgentState):
            message = state["messages"][-1]
            user_input = message.content  # 用户的输入

            docs = self.vector_store.similarity_search(user_input, k=5)

            chat_history = [doc.page_content for doc in docs]

            # 加工后的输入
            final_input = f"""
                用户的问题: {user_input}
                
                ```中的是历史对话记录:
                ```
                {chat_history}
                ```
                
                请你参考历史对话记录回答用户的问题，如果对话记录与用户的问题无关，请忽略对话记录。
            """

            return {"messages": HumanMessage(content=final_input), "user_input": user_input, "role": state["role"]}

        def router(state: AgentState):
            role = state["role"]

            if role.value == Role.Yi.value:
                return "yi"

            if role.value == Role.Ying.value:
                return "ying"

            return "end"

        def ying(state: AgentState):
            message = state["messages"][-1]

            # 加工后的输入
            final_input = message.content

            response = self.ying_model.invoke(final_input)

            return {"messages": [response]}

        def yi(state: AgentState):
            message = state["messages"][-1]

            # 加工后的输入
            final_input = message.content

            response = self.yi_model.invoke(final_input)

            return {"messages": [response]}

        def save_memory(state: AgentState):
            # 用户的输入
            user_input = state["user_input"]

            message = state["messages"][-1]
            res = message.content

            role = state["role"]

            chat_history = f"""
                历史问题：f{user_input}
                
                历史回答：f{res}
                
                回答人：f{role.value}
            """

            self.vector_store.add_texts(texts=[chat_history])

            return state

        workflow = StateGraph(AgentState)

        workflow.add_node("retrieve_memory", retrieve_memory)
        workflow.add_node("yi", yi)
        workflow.add_node("ying", ying)
        workflow.add_node("save_memory", save_memory)

        workflow.add_edge(START, "retrieve_memory")

        workflow.add_conditional_edges(
            "retrieve_memory",
            router,
            {
                "yi": "yi",
                "ying": "ying",
                "end": END
            }
        )

        workflow.add_edge("yi", "save_memory")
        workflow.add_edge("ying", "save_memory")
        workflow.add_edge("save_memory", END)

        self.agent = workflow.compile()

    def invoke(self, user_input: str, role: Role):
        state = AgentState(
            messages=[HumanMessage(content=user_input)],
            user_input=user_input,
            role=role
        )

        response = self.agent.invoke(state)

        return response["messages"][-1].content
