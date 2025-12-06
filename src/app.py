import os
from typing import Any, Dict, List
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from vectordb import VectorDB
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()


def load_documents() -> List[str]:
    """
    Load documents for demonstration.

    Returns:
        List of sample documents
    """

    CURRENT_FILE_DIR = os.path.dirname(os.path.abspath(__file__))

# Go up one level from 'src' to the project root
    PROJECT_ROOT_DIR = os.path.abspath(os.path.join(CURRENT_FILE_DIR, os.pardir))

# Join the root directory with the 'data' folder
    DATA_DIR = os.path.join(PROJECT_ROOT_DIR, "data")

    FILE_PATTERN = "*.txt"

# Verification print (Keep this line for debugging!)
    print(f"DEBUG: Attempting to load files from: {DATA_DIR}")

    loader = DirectoryLoader(
    path=DATA_DIR,
    glob=FILE_PATTERN,
    loader_cls=TextLoader,
    recursive=True
    )

    try:
       documents: list[Document] = loader.load()

    # --- 4. Verification and Output ---
       print(f"Successfully loaded {len(documents)} document(s).")

       if not documents:
            print("No documents found to process.")
            return []
              # Print a snippet of the first loaded document for verification
       first_doc = documents[0]
       print("-" * 50)
       print(f"📄 First Document Source: {first_doc.metadata.get('source', 'N/A')}")
       print(f"📝 Content Snippet (first 100 chars):\n{first_doc.page_content[:100]}...")
       print("-" * 50)

       results: List[str] = [doc.page_content for doc in documents]

       return results

    except Exception as e:
       print(f"An error occurred during loading: {e}")
       results = []


    # TODO: Implement document loading
    # HINT: Read the documents from the data directory
    # HINT: Return a list of documents
    # HINT: Your implementation depends on the type of documents you are using (.txt, .pdf, etc.)

    # Your implementation here
    


class RAGAssistant:
    """
    A simple RAG-based AI assistant using ChromaDB and multiple LLM providers.
    Supports OpenAI, Groq, and Google Gemini APIs.
    """

    def __init__(self):
        """Initialize the RAG assistant."""
        # Initialize LLM - check for available API keys in order of preference
        self.llm = self._initialize_llm()
        if not self.llm:
            raise ValueError(
                "No valid API key found. Please set one of: "
                "OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY in your .env file"
            )

        # Initialize vector database
        self.vector_db = VectorDB()

        

        # Create RAG prompt template
        # TODO: Implement your RAG prompt template
        # HINT: Use ChatPromptTemplate.from_template() with a template string
        # HINT: Your template should include placeholders for {context} and {question}
        # HINT: Design your prompt to effectively use retrieved context to answer questions
        self.prompt_template = None  # Your implementation here

        # Create RAG prompt template
        
        # Define the system prompt (instructions for the LLM)
        template = """
        You are an intelligent, helpful RAG assistant. 
        Your task is to answer the user's question ONLY based on the provided context. 
        If the context does not contain the answer, you must state: "The provided documents do not contain enough information to answer this question." 
        Do not use any external knowledge.

        CONTEXT:
        {context}

        QUESTION:
        {question}
        """
        
        # Use ChatPromptTemplate.from_template() to create the runnable prompt
        self.prompt_template = ChatPromptTemplate.from_template(template) # <--- THIS IS THE FULFILLED CODE

        # Create the chain
        # The chain specifies the flow: Prompt -> LLM -> Output Parser
        self.chain = self.prompt_template | self.llm | StrOutputParser() # <--- THIS IS THE FULFILLED CODE

        # Create the chain
        self.chain = self.prompt_template | self.llm | StrOutputParser()

        print("RAG Assistant initialized successfully")

    def _initialize_llm(self):
        """
        Initialize the LLM by checking for available API keys.
        Tries OpenAI, Groq, and Google Gemini in that order.
        """
        # Check for OpenAI API key
        if os.getenv("OPENAI_API_KEY"):
            model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            print(f"Using OpenAI model: {model_name}")
            return ChatOpenAI(
                api_key=os.getenv("OPENAI_API_KEY"), model=model_name, temperature=0.0
            )

        elif os.getenv("GROQ_API_KEY"):
            model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            print(f"Using Groq model: {model_name}")
            return ChatGroq(
                api_key=os.getenv("GROQ_API_KEY"), model=model_name, temperature=0.0
            )

        elif os.getenv("GOOGLE_API_KEY"):
            model_name = os.getenv("GOOGLE_MODEL", "gemini-2.0-flash")
            print(f"Using Google Gemini model: {model_name}")
            return ChatGoogleGenerativeAI(
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                model=model_name,
                temperature=0.0,
            )

        else:
            raise ValueError(
                "No valid API key found. Please set one of: OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY in your .env file"
            )
    def generate_response(self, question: str, n_results: int = 3) -> Dict[str, Any]:
        """
        Runs the RAG pipeline (Retrieval + Generation).
        """
        # 1. Retrieval
        # Retrieve context (chunks) from the vector database
        
        search_results = self.vector_db.search(
           query=question,
           n_results=n_results
        )

        retrieved_docs = search_results["documents"]

        
        # 2. Formatting Context
        # Join the list of retrieved document chunks into a single string
        context: str = "\n\n---\n\n".join(retrieved_docs)
        
        # 3. Generation (Invoking the LangChain Chain)
        # The chain takes the context and the question as input
        answer: str = self.chain.invoke(
            {"context": context, "question": question}
        )
        
        # Return the data, including the answer for the 'invoke' method to extract
        return {
            "answer": answer,
            "context_used": context,
            "chunks_retrieved": retrieved_docs
        } 
    def add_documents(self, documents: List) -> None:
        """
        Add documents to the knowledge base.

        This function acts as a wrapper, passing the raw documents 
        to the VectorDB for chunking, embedding, and storage.

        Args:
            documents: List of raw text documents (strings) loaded from the file system.
        """
        print("-" * 50)
        print("Starting document ingestion into VectorDB...")
        
        # Calls the method implemented in the VectorDB class
        self.vector_db.add_documents(documents)
        
        print("Document ingestion process initiated by RAGAssistant.")
        print("-" * 50)

    def invoke(self, input: str, n_results: int = 3) -> str:
        """
        Query the RAG assistant.

        This function runs the full RAG pipeline (Retrieval + Generation).

        Args:
            input: User's input question.
            n_results: Number of relevant chunks to retrieve.

        Returns:
            The final answer string generated by the LLM.
        """
        
        # --- 1. Run the Full RAG Pipeline ---
        # We call the comprehensive generate_response method, passing the input question
        # and the desired number of chunks (n_results).
        response_data: Dict[str, Any] = self.generate_response(
            question=input, 
            n_results=n_results
        )
        
        # --- 2. Extract and Return the Answer ---
        # The template asks for a string return, so we extract the 'answer' key.
        llm_answer: str = response_data.get("answer", "An error occurred while generating the response.")
        
        return llm_answer

def main():
    """Main function to demonstrate the RAG assistant."""
    try:
        # Initialize the RAG assistant
        print("Initializing RAG Assistant...")
        assistant = RAGAssistant()

        # Load sample documents
        print("\nLoading documents...")
        sample_docs = load_documents()
        print(f"Loaded {len(sample_docs)} sample documents")

        assistant.add_documents(sample_docs)

        done = False

        while not done:
            question = input("Enter a question or 'quit' to exit: ")
            if question.lower() == "quit":
                done = True
            else:
                result = assistant.invoke(question)
                print(result)

    except Exception as e:
        print(f"Error running RAG assistant: {e}")
        print("Make sure you have set up your .env file with at least one API key:")
        print("- OPENAI_API_KEY (OpenAI GPT models)")
        print("- GROQ_API_KEY (Groq Llama models)")
        print("- GOOGLE_API_KEY (Google Gemini models)")


   

if __name__ == "__main__":
   main()
