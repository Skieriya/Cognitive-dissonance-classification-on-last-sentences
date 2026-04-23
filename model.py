import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer, util
import numpy as np

class DissonanceModel:
    def __init__(self, model_name="answerdotai/ModernBERT-base"):
        print(f"Initializing model: {model_name}")
        self.model_name = model_name
        self.st_model = SentenceTransformer(model_name)
        self.peace_text = "i am a good person and i am at peace"
        self.peace_emb = self.st_model.encode(self.peace_text, normalize_embeddings=True)

    def get_dissonance_score(self, text):
        if not isinstance(text, str) or not text.strip():
            return 0.0
        actual_emb = self.st_model.encode(text, normalize_embeddings=True)
        distance = np.linalg.norm(self.peace_emb - actual_emb)
        similarity = util.cos_sim(self.peace_emb, actual_emb).item()
        word_count = len(text.split())
        complexity = np.log1p(word_count)
        score = (distance * complexity) / (distance + similarity + 1e-9)
        return score

    def get_mental_state(self, score):
        if score < 1.3:
            return "resolved"
        elif score < 1.6:
            return "justification"
        else:
            return "high conflict"

    def compute_semantic_distance(self, text):
        if not isinstance(text, str) or not text.strip():
            return 0.0
        emb = self.st_model.encode(text, normalize_embeddings=True)
        similarity = util.cos_sim(emb, self.peace_emb).item()
        return 1 - similarity
