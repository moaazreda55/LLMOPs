import os 
from typing import List,Optional,Dict,Any
from operator import itemgetter
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from prompt.prompt_lib import PROMPT_REGISTRY
from utils.model_loader import ModelLoader





class ConverstionalRag:


    def __init__(self):
        self.llm = ModelLoader().load_llm()
        self.retriver = None
        self.chain = None

    def load_retriever(self,index_path:str,embedding):
        # embedding = ModelLoader().load_embedding()

        vectorestore = FAISS.load_local(
            index_path,
            embedding,
            allow_dangerous_deserialization=True
        )

        self.retriver = vectorestore.as_retriever()

    def ask(self,question,chat_history:Optional[List[BaseMessage]]):
        if not self.chain:
            raise ValueError("Chain not built")
        
        payload = {
            "input": question,
            "chat_history": chat_history or []
        }

        return self.chain.invoke(payload)
    
    def build_chain(self):
        contextualize_prompt = PROMPT_REGISTRY["contextualize_question"]
        qa_prompt = PROMPT_REGISTRY["context_qa"]

        rewrite = (
            {
                "input": itemgetter("input"),
                "chat_history": itemgetter("chat_history")
            }
       
        | contextualize_prompt
        | self.llm
        | StrOutputParser()
    )
        retrive = rewrite | self.retriver

        self.chain = (
            {
                "context": retrive,
                "input": itemgetter("input"),
                "chat_history": itemgetter("chat_history")
            }
            | qa_prompt
            | self.llm
            | StrOutputParser()
        )