from pathlib import Path
from typing import Iterable,List
from langchain_community.document_loaders import PyPDFLoader,TextLoader,Docx2txtLoader
from langchain_classic.schema import Document
from fastapi import UploadFile


LoaderMap = {
    ".pdf": PyPDFLoader,
    ".docs": Docx2txtLoader,
    ".txt": lambda path: TextLoader(path,encoding="utf-8")
}

def load_document(paths: Path) -> List[Document]:
    docs: List[Document] = []

    for path in paths:
        ext = path.suffix.lower()

        loader_class = LoaderMap.get(ext)
        if not loader_class:
            print(f"Skipping unsupported file {path}")
            continue

        loader = loader_class(str(path))
        docs.extend(loader.load())

    return docs

class FastapiFileAdapter:

    def __init__(self,file:UploadFile):
        self.file = file
        self.name = file.filename or "file"

    def read(self) -> bytes:
        self.file.file.seek(0)
        return self.file.file.read()


