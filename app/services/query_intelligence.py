"""
Query Intelligence Service - Enhances user queries for better retrieval
"""
import re
import logging
from typing import List, Tuple, Dict

logger = logging.getLogger(__name__)

# Domain-specific expansion dictionary for AI/ML topics
DOMAIN_EXPANSIONS: Dict[str, List[str]] = {
    "ml": ["machine learning", "statistical learning"],
    "ai": ["artificial intelligence", "intelligent systems"],
    "nn": ["neural network", "deep neural network"],
    "nlp": ["natural language processing", "text analysis", "language model"],
    "cv": ["computer vision", "image recognition", "visual recognition"],
    "rl": ["reinforcement learning", "reward learning"],
    "dl": ["deep learning", "neural networks"],
    "llm": ["large language model", "language model", "foundation model"],
    "gpt": ["generative pre-trained transformer", "language model"],
    "bert": ["bidirectional encoder representations", "language model"],
    "cnn": ["convolutional neural network", "convolution"],
    "rnn": ["recurrent neural network", "sequence model"],
    "lstm": ["long short-term memory", "recurrent network"],
    "gan": ["generative adversarial network", "generative model"],
    "vae": ["variational autoencoder", "generative model"],
    "svm": ["support vector machine", "classification"],
    "knn": ["k-nearest neighbors", "similarity search"],
    "pca": ["principal component analysis", "dimensionality reduction"],
    "sgd": ["stochastic gradient descent", "optimization"],
    "adam": ["adaptive moment estimation", "optimizer"],
    "transformer": ["attention mechanism", "self-attention", "encoder decoder"],
    "attention": ["self-attention", "cross-attention", "attention mechanism"],
    "embedding": ["vector representation", "dense representation", "latent space"],
    "fine-tuning": ["transfer learning", "model adaptation", "domain adaptation"],
    "inference": ["model prediction", "forward pass"],
    "backprop": ["backpropagation", "gradient computation"],
    "regularization": ["dropout", "weight decay", "overfitting prevention"],
    "clustering": ["unsupervised learning", "grouping", "k-means"],
    "classification": ["categorization", "prediction", "labeling"],
    "regression": ["continuous prediction", "estimation"],
    "overfitting": ["generalization", "model complexity", "variance"],
    "underfitting": ["bias", "model capacity"],
    "hyperparameter": ["model configuration", "learning rate", "tuning"],
    "epoch": ["training iteration", "dataset pass"],
    "batch": ["mini-batch", "training batch", "batch size"],
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can",
    "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "i", "me", "my", "we", "our", "you", "your", "it", "its",
    "this", "that", "these", "those", "tell", "explain", "what",
    "how", "why", "when", "where", "who", "which", "give", "show",
}

QUERY_TEMPLATES = [
    "{query} overview introduction",
    "{query} techniques methods approaches",
    "{query} applications use cases examples",
    "{query} challenges limitations problems",
    "{query} recent advances improvements",
]


class QueryIntelligenceService:
    """Enhances queries using domain knowledge and NLP techniques."""

    def clean_query(self, query: str) -> str:
        """Basic query cleaning."""
        query = query.strip().lower()
        query = re.sub(r'\s+', ' ', query)
        query = re.sub(r'[^\w\s\-]', '', query)
        return query

    def expand_abbreviations(self, query: str) -> str:
        """Expand domain-specific abbreviations."""
        words = query.split()
        expanded = []
        for word in words:
            w = word.lower().rstrip('s')  # simple plural handling
            if w in DOMAIN_EXPANSIONS:
                expanded.append(word)
                expanded.extend(DOMAIN_EXPANSIONS[w])
            else:
                expanded.append(word)
        return " ".join(expanded)

    def remove_stopwords(self, query: str) -> str:
        """Remove common stopwords but keep domain terms."""
        words = query.split()
        filtered = [w for w in words if w.lower() not in STOPWORDS]
        return " ".join(filtered) if filtered else query

    def extract_key_concepts(self, query: str) -> List[str]:
        """Extract main concepts from query."""
        clean = self.remove_stopwords(query)
        words = clean.split()
        # Prioritize multi-word known terms
        concepts = []
        i = 0
        while i < len(words):
            if i < len(words) - 1:
                bigram = f"{words[i]} {words[i+1]}".lower()
                found = False
                for key, expansions in DOMAIN_EXPANSIONS.items():
                    if bigram in expansions or bigram == key:
                        concepts.append(bigram)
                        i += 2
                        found = True
                        break
                if not found:
                    concepts.append(words[i])
                    i += 1
            else:
                concepts.append(words[i])
                i += 1
        return concepts

    def enhance_query(self, original_query: str) -> Tuple[str, List[str]]:
        """
        Main enhancement pipeline.
        Returns (enhanced_query, list_of_thinking_steps_descriptions)
        """
        steps = []

        # Step 1: Clean
        cleaned = self.clean_query(original_query)
        steps.append(f"Cleaned query: '{cleaned}'")

        # Step 2: Expand abbreviations
        expanded = self.expand_abbreviations(cleaned)
        if expanded != cleaned:
            steps.append(f"Expanded abbreviations in '{cleaned}'")
        else:
            steps.append("No abbreviations found to expand")

        # Step 3: Extract concepts
        concepts = self.extract_key_concepts(expanded)
        steps.append(f"Key concepts identified: {', '.join(concepts[:5])}")

        # Step 4: Build enhanced query
        enhanced = expanded
        steps.append(f"Enhanced query ready for vector search")

        return enhanced, steps

    def generate_suggestions(self, partial_query: str, max_suggestions: int = 5) -> List[str]:
        """Generate query suggestions from partial input."""
        partial = partial_query.lower().strip()
        suggestions = set()

        # Template-based suggestions
        for template in QUERY_TEMPLATES[:max_suggestions]:
            suggestions.add(template.format(query=partial))

        # Abbreviation-based suggestions
        words = partial.split()
        for word in words:
            w = word.lower()
            if w in DOMAIN_EXPANSIONS:
                for exp in DOMAIN_EXPANSIONS[w][:2]:
                    suggestions.add(f"{exp} {' '.join(w2 for w2 in words if w2 != word)}".strip())

        # Domain topic suggestions
        domain_topics = [
            "neural networks architecture design",
            "transformer attention mechanism",
            "large language models training",
            "machine learning optimization techniques",
            "deep learning computer vision",
            "natural language processing embeddings",
            "reinforcement learning reward functions",
            "generative models GANs VAEs",
            "transfer learning fine tuning",
            "explainable AI interpretability",
        ]
        for topic in domain_topics:
            if any(word in topic for word in partial.split()):
                suggestions.add(topic)

        result = list(suggestions)[:max_suggestions]
        return result

    def generate_enhanced_alternatives(self, query: str) -> List[str]:
        """Generate semantically enhanced alternative queries."""
        enhanced_base, _ = self.enhance_query(query)
        alternatives = []

        for template in QUERY_TEMPLATES:
            alt = template.format(query=enhanced_base)
            if alt not in alternatives:
                alternatives.append(alt)

        return alternatives[:5]


query_intelligence = QueryIntelligenceService()
