
from langchain_community.embeddings import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage

# create a state
llm= ChatGroq(
    model= "openai/gpt-oss-120b",
    api_key= "api-key",
    temperature= 0.4
)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}

# Checkpointer
checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

# class LLMState(TypedDict):

#     question: str
#     answer: str

# def llm_qa(state: LLMState) -> LLMState:

#     # extract the question from state
#     question = state['question']

#     # form a prompt
#     prompt = f'Answer the following question {question}'

#     # ask that question to the LLM
#     answer = model.invoke(prompt)
# #     answer=client.chat.completions.create(
# #     model="openai/gpt-oss-120b",
# #     messages=[
# #       {
# #         "role": "user",
# #         "content": prompt
# #       }
# #     ],
# #     temperature=1,
# #     max_completion_tokens=8192,
# #     top_p=1,
# #     reasoning_effort="medium",
# #     stream=True,
# #     stop=None
# # )

#     # update the answer in the state
#     state['answer'] = answer.content

#     return state

# # create our graph

# graph = StateGraph(LLMState)

# # add nodes
# graph.add_node('llm_qa', llm_qa)

# # add edges
# graph.add_edge(START, 'llm_qa')
# graph.add_edge('llm_qa', END)

# # compile
# workflow = graph.compile()
# print(workflow)

# # execute

# intial_state = {'question': 'How far is moon from the earth?'}

# final_state = workflow.invoke(intial_state)

# print(final_state['answer'])