import os 
from dotenv import load_dotenv
from utils.config_loader import load_config
from langchain_google_genai import GoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings




class APIkeyManger:
    pass

class ModelLoader:

    def __init__(self):

        load_dotenv()
        self.config = load_config()
        
    def load_embedding(self):

        emd_config = self.config['embedding_model']
        return HuggingFaceEmbeddings(model_name=f"{emd_config['model_name']}")

    def load_llm(self):

        llm_config = self.config['llm']['google']

        return GoogleGenerativeAI(model=llm_config['model_name'])