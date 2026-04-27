from typing import Iterable,List
from pathlib import Path

from langchain_classic.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from utils.document_ops import load_document
from utils.model_loader import ModelLoader
from utils.file_save import save_uploaded_files

class ChatIngester:
    def __init__(self,base_dir,index_dir):

        # self.model_loader = ModelLoader()
        self.base_dir = Path(base_dir)
        self.index_dir = Path(index_dir)

        self.base_dir.mkdir(parents=True,exist_ok=True)
        self.index_dir.mkdir(parents=True,exist_ok=True)


    def _split(self,docs:List[Document]):

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        return splitter.split_documents(docs)

    async def ingest(self,upload_files,embedding):

        paths = await save_uploaded_files(upload_files,self.base_dir)

        docs = load_document(paths)
        if not docs:
            raise ValueError("no document loaded")
        
        chunks = self._split(docs)

        # embedding = self.model_loader.load_embedding()

        text = [c.page_content for c in chunks]

        metadatas = [c.metadata for c in chunks]

        vectorstore = FAISS.from_texts(
            texts=text,
            embedding=embedding,
            metadatas=metadatas
        )
        vectorstore.save_local(str(self.index_dir))
        return vectorstore.as_retriever()


        