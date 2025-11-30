import os
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader
)
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


class RAGSystem:
    def __init__(
        self,
        model_name: str = "llama3.2",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        persist_directory: str = "./chroma_db"
    ):
        """Initialize RAG system with local/free models"""
        print("Initializing RAG System...")
        

        cache_dir = os.path.join(os.getcwd(), ".cache")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ['HF_HOME'] = cache_dir
        os.environ['TRANSFORMERS_CACHE'] = cache_dir
        

        print(f"Loading embeddings: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            cache_folder=cache_dir
        )
        

        print(f" Loading LLM: {model_name}")
        self.llm = Ollama(
            model=model_name,
            temperature=0.7
        )
        
        self.persist_directory = persist_directory
        self.vectorstore = None
        self.qa_chain = None
        
        print(" RAG System initialized!\n")
    
    def load_documents(self, source_path: str, file_type: str = "auto"):
        """Load documents from various sources"""
        print(f"Loading documents from: {source_path}")
        
        if file_type == "directory" or os.path.isdir(source_path):
            loader = DirectoryLoader(
                source_path,
                glob="**/*.txt",
                loader_cls=TextLoader
            )
        elif file_type == "pdf" or source_path.endswith('.pdf'):
            loader = PyPDFLoader(source_path)
        else:
            loader = TextLoader(source_path)
        
        documents = loader.load()
        print(f"Loaded {len(documents)} document(s)\n")
        return documents
    
    def create_vectorstore(self, documents: List, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Split documents and create vector store"""
        print(" Splitting documents into chunks...")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        texts = text_splitter.split_documents(documents)
        print(f"Created {len(texts)} chunks\n")
        
        print("Creating vector database...")
        self.vectorstore = Chroma.from_documents(
            documents=texts,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        print(f" Vector database created and saved to {self.persist_directory}\n")
        return self.vectorstore
    
    def load_existing_vectorstore(self):
        """Load an existing vector store from disk"""
        print(f"Loading existing vector database from {self.persist_directory}")
        
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        print(" Vector database loaded!\n")
        return self.vectorstore
    
    def setup_qa_chain(self, k: int = 4):
        """Setup the Question-Answering chain"""
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Load or create one first.")
        
        print("Setting up QA chain...")
        

        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": k}
        )
        

        template = """
You are an intelligent assistant. 
Use the context below *if relevant*, but you may also use your own knowledge.

Context:
{context}

Question:
{question}
"""
        prompt = ChatPromptTemplate.from_template(template)
        

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        self.qa_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        

        self.retriever = retriever
        
        print(" QA chain ready!\n")
        return self.qa_chain
        
    def query(self, question: str, show_sources: bool = True):
        """Query the RAG system or fallback to LLM if no docs found"""
        if not hasattr(self, "retriever"):
            raise ValueError("Retriever not initialized. Run setup_qa_chain() first.")
        
        print(f"\n Question: {question}")
        print(" Thinking...\n")
    

        try:
            sources = self.retriever.invoke(question)
        except Exception as e:
            print(f"⚠️ Retriever error: {e}")
            sources = []
    

        if sources and len(sources) > 0:
            context = "\n".join(doc.page_content for doc in sources)
            prompt = f"""Answer using this context below:
    {context}
    
    Question: {question}
    Answer:"""
        else:

            prompt = f"""No context was found in the documents.
    Answer the question using your own knowledge:
    Question: {question}
    Answer:"""
    

        response = self.llm.invoke(prompt)
        print(f"\n✨ Answer:\n{response}\n")
    
        if show_sources and sources:
            print("Sources:")
            for i, doc in enumerate(sources, 1):
                src = doc.metadata.get("source", "Unknown")
                print(f"[{i}] {src}")
    
        return response
        
def main():

    
    print("="*80)
    print("🎓 RAG System - FREE Implementation")
    print("="*80 + "\n")
    

    rag = RAGSystem(
        model_name="llama3.2",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2"
    )
    

    documents = rag.load_documents("./documents", file_type="directory")
    

    rag.create_vectorstore(documents, chunk_size=1000, chunk_overlap=200)
    

    rag.setup_qa_chain(k=4)
    

    result = rag.query(
        "What is the main topic of these documents?",
        show_sources=True
    )
    

    print("\n" + "="*80)
    print("Interactive Mode - Type 'quit' to exit")
    print("="*80 + "\n")
    
    while True:
        question = input("Your question: ")
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if question.strip():
            rag.query(question, show_sources=False)
            print("\n" + "-"*80 + "\n")


if __name__ == "__main__":    
    main()