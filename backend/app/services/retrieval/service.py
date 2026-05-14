import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any
from app.domain.models.shot import Shot
import chromadb
from chromadb.utils import embedding_functions

logger = logging.getLogger(__name__)

class RetrievalService:
    """
    Handles retrieval of technical coaching fragments from the knowledge base using
    ChromaDB as a Vector Store and OpenAI for embeddings generation.
    """
    def __init__(self, kb_path: str = "data/knowledge_base/kb.json", db_path: str = "data/chroma_db"):
        self.kb_path = Path(kb_path)
        self.db_path = Path(db_path)
        
        # Init OpenAI Embedding Function
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            logger.warning("OPENAI_API_KEY no encontrada. ChromaDB fallará al generar embeddings.")
            
        self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=api_key,
            model_name="text-embedding-3-large"
        )
        
        # Init ChromaDB Persistent Client
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.db_path))
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name="futsal_knowledge",
            embedding_function=self.embedding_fn
        )
        
        # Popula la DB si está vacía
        if self.collection.count() == 0:
            self._populate_db()

    def _populate_db(self) -> None:
        """Lee kb.json, crea embeddings vía OpenAI y hace upsert a ChromaDB."""
        if not self.kb_path.exists():
            logger.error(f"Knowledge base not found at {self.kb_path}. Cannot populate VectorDB.")
            return
            
        logger.info("Inicializando ChromaDB... Generando Embeddings de OpenAI para la Base de Conocimiento.")
        with open(self.kb_path, 'r', encoding='utf-8') as f:
            kb_data = json.load(f)
            
        ids = []
        documents = []
        metadatas = []
        
        for item in kb_data:
            ids.append(item["id"])
            # Creamos un documento con rico contenido semántico (fallos y soluciones)
            doc_text = f"Técnica o fallo biomecánico: {item['category']}. Consejo técnico a aplicar: {item['technical_tip']}"
            documents.append(doc_text)
            
            # Guardamos la metadata para reconstruir la salida
            meta = {
                "id": item["id"],
                "category": item["category"],
                "technical_tip": item["technical_tip"],
                "evidence_threshold": str(item.get("evidence_threshold", "")),
                "priority": item.get("priority", "low")
            }
            if "reference" in item:
                meta["reference"] = item["reference"]
                
            metadatas.append(meta)
            
        # Inserción masiva en ChromaDB
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        logger.info(f"Éxito: {len(kb_data)} consejos técnicos guardados estructuradamente en la BBDD Vectorial.")

    def retrieve_context(self, shot: Shot, rules_feedback: Dict[str, Any]) -> List[Dict]:
        """
        Búsqueda Semántica (*Cosine Similarity*):
        Calcula el embedding del "problema" del jugador y recupera los fragmentos de futsal más afines.
        """
        issues = rules_feedback.get("issues_detected", [])
        issues_str = ", ".join(issues) if issues else "técnica biomecánica adecuada, sin problemas mayores"
        
        # Transformamos _ en espacio para que tenga más semántica
        zone = str(shot.impact_zone).replace("_", " ") if shot.impact_zone else "desconocida"
        
        # 1. Construimos la Query en lenguaje natural basada en el Ground Truth y la cinemática
        query_text = (
            f"El jugador tuvo un disparo de futsal dirigido a la zona del arco: {zone}. "
            f"Al analizar la biomecánica, los defectos técnicos o características detectadas fueron: {issues_str}. "
            f"Buscamos consejos para corregir exactamente estos errores cinemáticos."
        )
        
        logger.info(f"[ChromaDB] Realizando Semantic Search con query: '{query_text}'")
        
        try:
            # 2. Inferencia de similitud vectorial
            results = self.collection.query(
                query_texts=[query_text],
                n_results=3,
                include=["metadatas", "distances"]
            )
            
            # 3. Reconstrucción y parseo
            retrieved_tips = []
            if results["metadatas"] and len(results["metadatas"]) > 0:
                for meta in results["metadatas"][0]:
                    retrieved_tips.append(dict(meta)) # cast metadata abstract dictionary back to plain dictionary
                    
            if results["distances"] and len(results["distances"]) > 0:
                # Loguear la distancia para propósitos de la tesis
                dists = [f"{d:.3f}" for d in results["distances"][0]]
                logger.debug(f"[ChromaDB] L2 distances / Cosine rank result: {', '.join(dists)}")
                
            return retrieved_tips
            
        except Exception as e:
            logger.error(f"[ChromaDB] Fallo en la inferencia RAG vectorial: {e}")
            return []
