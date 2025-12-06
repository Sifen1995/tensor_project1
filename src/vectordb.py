import os
import chromadb
import uuid
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


class VectorDB:
    """
    A simple vector database wrapper using ChromaDB with HuggingFace embeddings.
    """

    def __init__(self, collection_name: str = None, embedding_model: str = None):
        """
        Initialize the vector database.

        Args:
            collection_name: Name of the ChromaDB collection
            embedding_model: HuggingFace model name for embeddings
        """
        self.collection_name = collection_name or os.getenv(
            "CHROMA_COLLECTION_NAME", "rag_documents"
        )
        self.embedding_model_name = embedding_model or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path="./chroma_db")

        # Load embedding model
        print(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "RAG document collection"},
        )

        print(f"Vector database initialized with collection: {self.collection_name}")

    def chunk_text(self, text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
        """
        Simple text chunking by splitting on spaces and grouping into chunks.

        Args:
            text: Input text to chunk
            chunk_size: Approximate number of characters per chunk

        Returns:
            List of text chunks
        """

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""] # Default separators hierarchy
        )
        
        chunks: List[str] = text_splitter.split_text(text)
                  
        return chunks

    def add_documents(self, documents: List[str]) -> None:
        """
        Add documents to the vector database.

        Args:
            documents: List of documents
        """
        # TODO: Implement document ingestion logic
        # HINT: Loop through each document in the documents list
        # HINT: Extract 'content' and 'metadata' from each document dict
        # HINT: Use self.chunk_text() to split each document into chunks
        # HINT: Create unique IDs for each chunk (e.g., "doc_0_chunk_0")
        # HINT: Use self.embedding_model.encode() to create embeddings for all chunks
        # HINT: Store the embeddings, documents, metadata, and IDs in your vector database
        # HINT: Print progress messages to inform the user

        print(f"Processing {len(documents)} documents...")

        all_chunk_texts: List[str] = []
        all_embeddings: List[List[float]] = []
        all_metadatas: List[dict] = []
        all_ids: List[str] = []
        print("Documents added to vector database")

        for doc_index, doc_text in enumerate(documents):
            
            # Use the existing chunking function (implemented previously)
            chunks: List[str] = self.chunk_text(doc_text)
            
            # Create embeddings for all chunks in the current document
            # The SentenceTransformer can process a list of strings efficiently
            # We convert the resulting NumPy array to a Python list for ChromaDB
            chunk_embeddings: List[List[float]] = self.embedding_model.encode(
                chunks, 
                convert_to_tensor=False
            ).tolist()

            for chunk_index, (chunk_text, embedding) in enumerate(zip(chunks, chunk_embeddings)):
                
                # Create a unique ID for the chunk (e.g., "doc_0_chunk_0")
                unique_id = f"doc_{doc_index}_chunk_{chunk_index}_{uuid.uuid4().hex[:6]}"
                
                # Add metadata (in this case, just the source document index)
                metadata = {"source_doc_index": doc_index, "chunk_index": chunk_index}

                all_chunk_texts.append(chunk_text)
                all_embeddings.append(embedding)
                all_metadatas.append(metadata)
                all_ids.append(unique_id)

        if all_ids:
            print(f"Ingesting a total of {len(all_ids)} chunks into ChromaDB...")
            
            self.collection.add(
                embeddings=all_embeddings,
                documents=all_chunk_texts,
                metadatas=all_metadatas,
                ids=all_ids
            )
            
            print(f"✅ Documents added to vector database ({len(all_ids)} chunks ingested).")
        else:
            print("⚠️ No chunks were generated. Nothing added to the database.")        

    
    
    def search(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Search for similar documents in the vector database.

        Args:
            query: Search query
            n_results: Number of results to return

        Returns:
            Dictionary containing search results with keys: 'documents', 'metadatas', 'distances', 'ids'
        """
        # TODO: Implement similarity search logic
        # HINT: Use self.embedding_model.encode([query]) to create query embedding
        # HINT: Convert the embedding to appropriate format for your vector database
        # HINT: Use your vector database's search/query method with the query embedding and n_results
        # HINT: Return a dictionary with keys: 'documents', 'metadatas', 'distances', 'ids'
        # HINT: Handle the case where results might be empty

        # Your implementation here

        print(f"Searching vector database for: '{query}'")

        try:
            # --- 1. Create Query Embedding ---
            # The SentenceTransformer expects a list, so we pass [query].
            # We convert the resulting NumPy array embedding into a Python list.
            query_embedding: List[float] = self.embedding_model.encode(
                [query],
                convert_to_tensor=False
            ).tolist()[0]  # [0] to extract the single embedding from the list

            # --- 2. Perform Similarity Search (ChromaDB Query) ---
            results = self.collection.query(
                query_embeddings=[query_embedding], # Chroma uses 'query_embeddings' for vector search
                n_results=n_results,
                include=['documents', 'metadatas', 'distances'] # Specify what data to return
            )

            # --- 3. Format and Return Results ---
            # ChromaDB returns results in nested lists, so we clean them up.
            if results and results.get("ids"):
                return {
                    "documents": results["documents"][0],
                    "metadatas": results["metadatas"][0],
                    "distances": results["distances"][0],
                    "ids": results["ids"][0],
                }
            else:
                print("⚠️ No results found in the vector database.")
                return {
                    "documents": [],
                    "metadatas": [],
                    "distances": [],
                    "ids": [],
                }
                
        except Exception as e:
            print(f"An error occurred during search: {e}")
            return {
                "documents": [],
                "metadatas": [],
                "distances": [],
                "ids": [],
            }
        
       
