import os
import faiss
import numpy as np
import pickle
from typing import List, Any
from sentence_transformers import SentenceTransformer
from src.embedding import EmbeddingPipeline

class FaissVectorStore:
    def __init__(self, persist_dir: str="faiss_store", embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",chunk_size : int = 1000, chunk_overlap : int = 200 ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok= True)
        self.index = None
        self.metadata = []
        self.embedding_model = embedding_model
        self.model = SentenceTransformer(embedding_model)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        print(f"[INFO] Loaded embedding Model : {embedding_model}")

    def build_from_documents(self, documents: List[Any]):

        print(f"[INFO] Building vector store from {len(documents)} raw documents...")

        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )

        chunks = emb_pipe.chunk_documents(documents)

        embeddings = emb_pipe.embed_chunks(chunks)

        metadatas = [
            {"text": chunk.page_content, **chunk.metadata}
            for chunk in chunks
        ]
        print("Chunks:", len(chunks))
        print("Generated embeddings:", len(embeddings))
        print("Generated metadata:", len(metadatas))
        embeddings = np.array(embeddings).astype("float32")

        self.add_embeddings(embeddings, metadatas)
        print("Metadata after adding:", len(self.metadata))

        self.save()

        print(f"[INFO] Vector store built and saved to {self.persist_dir}")

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")

        if metadatas is None or len(metadatas) != embeddings.shape[0]:
            raise ValueError("Number of metadata records must match number of embeddings")

        dim = embeddings.shape[1]

        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)

        self.metadata.extend(metadatas)

        print(f"[INFO] Added {embeddings.shape[0]} vectors to FAISS index.")

    def save(self):

        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pk1")

        faiss.write_index(self.index, faiss_path)

        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

        print("[INFO] FAISS index and metadata saved successfully")

    def load(self):

        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pk1")

        self.index = faiss.read_index(faiss_path)

        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        print("Metadata type:", type(self.metadata))
        print("Metadata length:", len(self.metadata))
        print("Metadata sample:", self.metadata[:2])
        print("FAISS vectors:", self.index.ntotal)
        print("Metadata records:", len(self.metadata))

        if self.index.ntotal != len(self.metadata):
            raise ValueError("FAISS vector count and metadata count do not match")

        print(f"[INFO] Loaded {self.index.ntotal} vectors and metadata records")

    def search(self, query_embedding: np.ndarray, top_k: int = 5):

        if self.index is None:
            raise ValueError("FAISS index is not loaded")

        D, I = self.index.search(query_embedding, top_k)

        results = []

        for idx, dist in zip(I[0], D[0]):

            if idx == -1:
                continue

            results.append({
                "index": int(idx),
                "distance": float(dist),
                "metadata": self.metadata[idx]
            })

        return results
    
    def query(self, query_text: str, top_k: int =5):
        print(f"[INFO] Querying vector store for : '{query_text}'")
        query_emb = self.model.encode([query_text]).astype('float32')
        return self.search(query_emb, top_k= top_k)

    

