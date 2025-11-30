import os
from typing import List
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader
)
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()
class RAGSystemGrok:
    def __init__(
        self,
        grok_api_key: str = None,
        model_name: str = "grok-beta",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        persist_directory: str = "./chroma_db"
    ):
        """Initialize RAG system with Grok API"""
        print("Initializing RAG System with Grok...")
        

        cache_dir = os.path.join(os.getcwd(), ".cache")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ['HF_HOME'] = cache_dir
        os.environ['TRANSFORMERS_CACHE'] = cache_dir
        

        print(f"📦 Loading embeddings: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            cache_folder=cache_dir
        )
        

        if grok_api_key is None:
            grok_api_key = os.getenv("XAI_API_KEY")
            print(grok_api_key)
            if not grok_api_key:
                raise ValueError(
                    "Grok API key required! Set XAI_API_KEY environment variable "
                    "or pass grok_api_key parameter."
                )
        
        print(f" Connecting to Grok: {model_name}")
        self.llm = ChatOpenAI(
            model=model_name,
            openai_api_key=grok_api_key,
            openai_api_base="https://api.x.ai/v1",
            temperature=0.7,
        )
        
        self.persist_directory = persist_directory
        self.vectorstore = None
        self.qa_chain = None
        
        print(" RAG System initialized with Grok!\n")
    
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
        print(f" Loaded {len(documents)} document(s)\n")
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
        print(f" Created {len(texts)} chunks\n")
        
        print("🗄️  Creating vector database...")
        self.vectorstore = Chroma.from_documents(
            documents=texts,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        print(f" Vector database created and saved to {self.persist_directory}\n")
        return self.vectorstore
    
    def load_existing_vectorstore(self):
        """Load an existing vector store from disk"""
        print(f"📂 Loading existing vector database from {self.persist_directory}")
        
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
        
        print(" Setting up QA chain with Grok...")
        

        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": k}
        )
        

        template = """You are an intelligent assistant powered by Grok.
Use the context below to answer the question. If the context doesn't contain relevant information, use your own knowledge but mention that you're going beyond the provided context.

Context:
{context}

Question: {question}

Provide a clear, detailed, and accurate answer:"""
        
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
        
        print("QA chain ready with Grok!\n")
        return self.qa_chain
    
    def query(self, question: str, show_sources: bool = True):
        """Query the RAG system using Grok"""
        if self.qa_chain is None:
            raise ValueError("QA chain not initialized. Run setup_qa_chain() first.")
        
        print(f"\n Question: {question}")
        print("Grok is thinking...\n")
        

        try:
            response = self.qa_chain.invoke(question)
        except Exception as e:
            print(f"Error: {e}")
            return None
        
        print(f" Answer:\n{response}\n")
        

        if show_sources:
            try:
                sources = self.retriever.invoke(question)
                if sources:
                    print(" Sources:")
                    for i, doc in enumerate(sources, 1):
                        src = doc.metadata.get("source", "Unknown")
                        preview = doc.page_content[:100].replace("\n", " ")
                        print(f"  [{i}] {src}")
                        print(f"      Preview: {preview}...")
            except Exception as e:
                print(f"  Could not retrieve sources: {e}")
        
        return response
    
    def chat(self, message: str):
        """Direct chat with Grok without RAG context"""
        print(f"\nYou: {message}")
        print(" Grok is thinking...\n")
        
        try:
            response = self.llm.invoke(message)
            content = response.content if hasattr(response, 'content') else str(response)
            print(f" Grok: {content}\n")
            return content
        except Exception as e:
            print(f" Error: {e}")
            return None


def main():
    """Main function to run the RAG system"""
    
    print("="*80)
    print(" RAG System - Powered by Grok")
    print("="*80 + "\n")
    

    try:
        rag = RAGSystemGrok(
            model_name="grok-beta",  
            embedding_model="sentence-transformers/all-MiniLM-L6-v2"
        )
    except ValueError as e:
        print(f" {e}")
        print("\nTo get your Grok API key:")
        print("1. Go to https://console.x.ai/")
        print("2. Sign up or log in")
        print("3. Navigate to API Keys section")
        print("4. Create a new API key")
        print("\nThen set it as an environment variable:")
        print("   export XAI_API_KEY='your-api-key-here'")
        return
    

    documents = rag.load_documents("./documents", file_type="directory")
    

    rag.create_vectorstore(documents, chunk_size=1000, chunk_overlap=200)
    

    rag.setup_qa_chain(k=4)
    

    print(" Testing with a sample query...\n")
    result = rag.query(
        "What is the main topic of these documents?",
        show_sources=True
    )
    

    print("\n" + "="*80)
    print(" Interactive Mode")
    print("="*80)
    print("Commands:")
    print("  - Type your question for RAG-powered answers")
    print("  - Type '/chat <message>' for direct Grok conversation")
    print("  - Type 'quit' to exit")
    print("="*80 + "\n")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not user_input:
            continue
        

        if user_input.startswith('/chat '):
            message = user_input[6:]
            rag.chat(message)
        else:
            rag.query(user_input, show_sources=True)
        
        print("\n" + "-"*80 + "\n")


if __name__ == "__main__":
    main()