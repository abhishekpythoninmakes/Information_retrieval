"""
Corpus Service - Manages the domain corpus and vector database
"""
import json
import logging
import time
from typing import List, Dict, Any, Optional
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, text

from app.core.database import AsyncSessionLocal
from app.core.config import settings
from app.models.db_models import Document
from app.services.embedding_service import embedding_service

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# AI/ML Domain Corpus  (50+ documents)
# ─────────────────────────────────────────────────────────────────────────────
AI_ML_CORPUS = [
    {
        "title": "Introduction to Neural Networks",
        "content": """Neural networks are computational models inspired by the human brain's structure and function.
        They consist of interconnected nodes (neurons) organized in layers: input, hidden, and output layers.
        Each connection has a weight that is adjusted during training. The network learns by minimizing a loss
        function through backpropagation and gradient descent. Neural networks excel at pattern recognition,
        classification, and regression tasks. Key concepts include activation functions (ReLU, sigmoid, tanh),
        weight initialization strategies, and regularization techniques to prevent overfitting. Deep neural
        networks with many hidden layers form the foundation of deep learning, enabling powerful representations
        of complex data distributions.""",
        "summary": "Foundational overview of neural networks, their architecture, learning mechanisms, and key concepts.",
        "category": "Deep Learning",
        "subcategory": "Fundamentals",
        "tags": ["neural networks", "deep learning", "backpropagation", "activation functions"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Transformer Architecture and Self-Attention",
        "content": """The Transformer architecture, introduced in 'Attention Is All You Need' (Vaswani et al., 2017),
        revolutionized natural language processing by replacing recurrence with self-attention mechanisms.
        Self-attention allows each position in a sequence to attend to all other positions, capturing long-range
        dependencies efficiently. The architecture uses multi-head attention, where attention is computed in
        parallel across multiple representation subspaces. Positional encodings inject sequence order information
        since the model has no inherent notion of position. The encoder-decoder structure processes input sequences
        and generates output sequences. Feed-forward sublayers and layer normalization complete each transformer block.
        Transformers scale exceptionally well and form the backbone of modern LLMs like GPT, BERT, and T5.""",
        "summary": "Deep dive into transformer architecture, self-attention mechanism, multi-head attention and positional encodings.",
        "category": "Natural Language Processing",
        "subcategory": "Transformers",
        "tags": ["transformer", "self-attention", "multi-head attention", "positional encoding", "NLP"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Convolutional Neural Networks for Computer Vision",
        "content": """Convolutional Neural Networks (CNNs) are specialized deep learning architectures designed
        for processing grid-like data, particularly images. The key operation is convolution: sliding a learnable
        filter over the input to produce feature maps. CNNs exploit three key ideas: local connectivity (each
        neuron connects to a small local region), parameter sharing (the same filter applied across positions),
        and pooling (spatial downsampling). Popular architectures include LeNet, AlexNet, VGG, ResNet, and
        EfficientNet. Residual connections in ResNet solve the vanishing gradient problem by allowing gradients
        to flow directly through skip connections. CNNs achieve state-of-the-art performance on image
        classification, object detection (YOLO, Faster R-CNN), semantic segmentation, and image generation tasks.""",
        "summary": "CNN architectures for computer vision: convolution operations, pooling, landmark architectures from LeNet to EfficientNet.",
        "category": "Computer Vision",
        "subcategory": "CNN Architectures",
        "tags": ["CNN", "computer vision", "image classification", "ResNet", "convolution"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Recurrent Neural Networks and LSTM",
        "content": """Recurrent Neural Networks (RNNs) process sequential data by maintaining a hidden state
        that captures information from previous time steps. The basic RNN suffers from vanishing and exploding
        gradients over long sequences. Long Short-Term Memory (LSTM) networks solve this with a gating mechanism:
        forget gate (what to discard), input gate (what new information to add), and output gate (what to expose).
        The cell state serves as long-term memory flowing through time steps. Gated Recurrent Units (GRUs)
        offer a simpler alternative with fewer parameters. Bidirectional RNNs process sequences in both
        directions for richer context. Applications include language modeling, machine translation, speech
        recognition, and time series forecasting. Although largely superseded by transformers for NLP,
        RNNs remain relevant for streaming and real-time applications.""",
        "summary": "RNNs and LSTMs for sequential data: gating mechanisms, vanishing gradients, and applications in NLP and time series.",
        "category": "Deep Learning",
        "subcategory": "Sequence Models",
        "tags": ["RNN", "LSTM", "GRU", "sequential data", "time series"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Generative Adversarial Networks (GANs)",
        "content": """Generative Adversarial Networks, introduced by Ian Goodfellow in 2014, consist of two
        competing neural networks: a generator that creates fake samples, and a discriminator that distinguishes
        real from fake. Training is a minimax game where the generator tries to fool the discriminator and the
        discriminator tries to catch fakes. Key variants include DCGAN (deep convolutional GAN), conditional GAN
        (cGAN, conditioning on labels), CycleGAN (unpaired image translation), StyleGAN (high-fidelity face
        generation), and Progressive GAN. Common training challenges include mode collapse, training instability,
        and gradient vanishing. Wasserstein GAN (WGAN) addresses instability using Wasserstein distance.
        Applications span image synthesis, super-resolution, image-to-image translation, data augmentation,
        and drug discovery.""",
        "summary": "GANs: adversarial training framework, generator-discriminator dynamics, key variants, and applications in generative modeling.",
        "category": "Generative Models",
        "subcategory": "GANs",
        "tags": ["GAN", "generative models", "image synthesis", "adversarial training", "deep learning"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Variational Autoencoders (VAEs)",
        "content": """Variational Autoencoders are generative models that learn a probabilistic latent space
        representation of data. Unlike traditional autoencoders, VAEs encode inputs as distributions (mean and
        variance) rather than point estimates. The reparameterization trick enables gradient flow through
        stochastic sampling. The loss combines reconstruction loss (how well the decoder reconstructs input)
        and KL divergence (regularizing the latent space toward a standard normal distribution). VAEs generate
        new data by sampling from the latent space. The latent space is continuous and structured, enabling
        smooth interpolation between data points. Conditional VAEs (CVAEs) enable conditional generation.
        VQ-VAE uses discrete latent codes for high-quality audio and image synthesis. Applications include
        image generation, anomaly detection, drug discovery, and representation learning.""",
        "summary": "VAEs: probabilistic autoencoders, reparameterization trick, KL divergence, latent space structure, and generative applications.",
        "category": "Generative Models",
        "subcategory": "VAEs",
        "tags": ["VAE", "generative models", "latent space", "probabilistic learning", "representation learning"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Reinforcement Learning Fundamentals",
        "content": """Reinforcement Learning (RL) is a learning paradigm where an agent learns to make decisions
        by interacting with an environment to maximize cumulative reward. Key concepts include: state (environment
        representation), action (agent's decisions), reward (feedback signal), policy (mapping from states to
        actions), and value function (expected future reward). The Bellman equation is central to value-based
        methods. Q-Learning learns action-value functions using temporal difference updates. Deep Q-Networks
        (DQN) use neural networks to approximate Q-values, achieving human-level Atari game performance.
        Policy gradient methods (REINFORCE, PPO, A3C) directly optimize the policy. Actor-Critic methods
        combine value and policy learning. Model-based RL learns an environment model for planning. RL succeeds
        in game playing (AlphaGo, OpenAI Five), robotics, and recommendation systems.""",
        "summary": "RL fundamentals: MDP framework, Q-learning, policy gradients, deep RL (DQN, PPO), and applications.",
        "category": "Reinforcement Learning",
        "subcategory": "Fundamentals",
        "tags": ["reinforcement learning", "Q-learning", "policy gradient", "DQN", "reward"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Large Language Models: Architecture and Training",
        "content": """Large Language Models (LLMs) are transformer-based models trained on massive text corpora
        to predict the next token. Scale is key: GPT-3 has 175B parameters, trained on hundreds of billions
        of tokens. Pre-training objectives include causal language modeling (GPT family) and masked language
        modeling (BERT). The emergent capabilities of LLMs—reasoning, code generation, few-shot learning—appear
        at scale thresholds. Instruction tuning (fine-tuning on instruction-response pairs) improves alignment.
        RLHF (Reinforcement Learning from Human Feedback) further aligns models using human preference data
        via reward model training and PPO optimization. Efficient training uses techniques like gradient
        checkpointing, mixed precision (fp16/bf16), and distributed training with ZeRO optimization.
        Key models include GPT-4, Claude, Gemini, LLaMA, and Mistral.""",
        "summary": "LLMs: transformer scale, pre-training, emergent capabilities, instruction tuning, RLHF, and key model families.",
        "category": "Natural Language Processing",
        "subcategory": "Large Language Models",
        "tags": ["LLM", "GPT", "BERT", "instruction tuning", "RLHF", "foundation models"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Transfer Learning and Fine-Tuning",
        "content": """Transfer learning leverages knowledge from pre-trained models for new tasks, dramatically
        reducing data and compute requirements. A pre-trained model on a large dataset captures general features
        transferable to related tasks. Fine-tuning strategies range from feature extraction (freezing all layers,
        training only a new head) to full fine-tuning (updating all parameters). Discriminative fine-tuning
        uses different learning rates for different layers. Domain-adaptive pre-training continues pre-training
        on domain-specific text. Parameter-efficient fine-tuning methods (PEFT) reduce trainable parameters:
        LoRA adds low-rank adaptation matrices, Prefix Tuning adds learnable tokens, and Adapter layers insert
        small trainable modules. Few-shot and zero-shot transfer leverage in-context learning of LLMs.
        Transfer learning is essential in computer vision (ImageNet pre-training) and NLP (BERT, GPT pre-training).""",
        "summary": "Transfer learning paradigms, fine-tuning strategies, PEFT methods (LoRA, adapters), and domain adaptation.",
        "category": "Machine Learning",
        "subcategory": "Transfer Learning",
        "tags": ["transfer learning", "fine-tuning", "LoRA", "PEFT", "domain adaptation"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Attention Mechanisms Beyond Self-Attention",
        "content": """Attention mechanisms allow neural networks to focus on relevant parts of the input.
        Bahdanau attention (2015) introduced soft attention for neural machine translation, computing alignment
        scores between encoder hidden states and decoder state. Luong attention simplified this with dot-product
        and general attention. Self-attention in transformers computes attention within a sequence. Cross-attention
        attends to a different sequence (as in encoder-decoder transformers). Sparse attention (Longformer,
        BigBird) reduces O(n²) complexity to O(n) by attending to local windows and global tokens. Linear
        attention approximates softmax attention with kernel methods. Flash Attention optimizes GPU memory
        access patterns for faster, memory-efficient exact attention. Multi-query attention (MQA) and grouped
        query attention (GQA) reduce KV cache during inference. Attention visualization provides interpretability.""",
        "summary": "Attention mechanisms: from Bahdanau to flash attention, sparse attention, and efficient attention variants.",
        "category": "Natural Language Processing",
        "subcategory": "Attention Mechanisms",
        "tags": ["attention", "self-attention", "flash attention", "sparse attention", "transformer"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Optimization Algorithms in Deep Learning",
        "content": """Optimization algorithms minimize the loss function during neural network training.
        Stochastic Gradient Descent (SGD) updates parameters using gradient estimates from mini-batches.
        Momentum accumulates past gradients to accelerate convergence. RMSProp adapts learning rates per
        parameter using a moving average of squared gradients. Adam combines momentum and RMSProp, maintaining
        first and second moment estimates. AdamW decouples weight decay from the gradient update, improving
        regularization. LAMB and LARS scale learning rates for large batch training. Learning rate schedules
        (cosine annealing, warmup, linear decay) are crucial for good convergence. Gradient clipping prevents
        exploding gradients. Second-order methods (L-BFGS) use curvature information but are expensive.
        Loss landscapes, saddle points, and local minima affect training dynamics and algorithm choice.""",
        "summary": "Deep learning optimizers: SGD, Adam, AdamW, learning rate schedules, gradient clipping, and convergence analysis.",
        "category": "Machine Learning",
        "subcategory": "Optimization",
        "tags": ["optimization", "SGD", "Adam", "AdamW", "learning rate", "gradient descent"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Regularization Techniques to Prevent Overfitting",
        "content": """Overfitting occurs when a model memorizes training data rather than generalizing.
        Regularization techniques constrain model complexity. L1 regularization (Lasso) promotes sparsity
        by penalizing absolute weight values. L2 regularization (Ridge/weight decay) penalizes squared weights,
        shrinking them toward zero. Dropout randomly deactivates neurons during training, acting as ensemble
        learning. DropConnect drops individual weights. Batch normalization normalizes layer inputs, providing
        implicit regularization. Early stopping monitors validation loss and stops training when it increases.
        Data augmentation artificially expands training data (flips, crops, color jitter for images).
        Label smoothing softens hard targets. Stochastic depth and DropPath drop entire residual branches.
        Mixup and CutMix interpolate between training samples. Cross-validation provides robust evaluation
        and helps tune regularization strength.""",
        "summary": "Regularization methods: L1/L2, dropout, batch norm, data augmentation, mixup, and strategies against overfitting.",
        "category": "Machine Learning",
        "subcategory": "Regularization",
        "tags": ["regularization", "dropout", "batch normalization", "overfitting", "data augmentation"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Unsupervised Learning: Clustering and Dimensionality Reduction",
        "content": """Unsupervised learning finds patterns in unlabeled data. Clustering groups similar data
        points: K-Means partitions into k groups by minimizing intra-cluster variance; DBSCAN discovers
        density-based clusters of arbitrary shape; Hierarchical clustering builds dendrograms. Gaussian
        Mixture Models (GMMs) provide soft probabilistic cluster assignments via EM algorithm.
        Dimensionality reduction maps high-dimensional data to lower dimensions. PCA finds orthogonal
        directions of maximum variance. t-SNE (t-distributed Stochastic Neighbor Embedding) preserves
        local structure for visualization. UMAP is faster than t-SNE and preserves global structure better.
        Autoencoders learn compressed representations. ICA separates independent source signals.
        Applications include data visualization, anomaly detection, feature learning, and preprocessing
        for supervised learning.""",
        "summary": "Unsupervised learning: K-means, DBSCAN, GMMs for clustering; PCA, t-SNE, UMAP for dimensionality reduction.",
        "category": "Machine Learning",
        "subcategory": "Unsupervised Learning",
        "tags": ["clustering", "PCA", "t-SNE", "UMAP", "unsupervised learning", "dimensionality reduction"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Natural Language Processing: From Bag-of-Words to Embeddings",
        "content": """NLP transforms text into machine-understandable representations. Classical methods use
        Bag-of-Words (BoW) and TF-IDF, ignoring word order but capturing frequency. N-gram models capture
        local word context. Word2Vec (2013) learns dense word embeddings using skip-gram and CBOW objectives;
        words with similar context have similar embeddings. GloVe combines global co-occurrence statistics
        with local context windows. FastText extends Word2Vec with subword information, handling out-of-vocabulary
        words. Contextualized embeddings (ELMo, BERT) produce different representations for the same word
        in different contexts. Sentence embeddings (Sentence-BERT, Universal Sentence Encoder) encode entire
        sentences. Tokenization strategies (BPE, WordPiece, SentencePiece) balance vocabulary size and
        coverage. Semantic similarity, text classification, named entity recognition, and machine translation
        are core NLP tasks.""",
        "summary": "NLP representation evolution: TF-IDF, Word2Vec, GloVe, BERT embeddings, tokenization, and core NLP tasks.",
        "category": "Natural Language Processing",
        "subcategory": "Text Representations",
        "tags": ["NLP", "word embeddings", "Word2Vec", "BERT", "TF-IDF", "tokenization"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Object Detection: YOLO and Beyond",
        "content": """Object detection identifies and localizes multiple objects in images with bounding boxes.
        Two-stage detectors (R-CNN family) first propose regions then classify them: Faster R-CNN uses
        Region Proposal Networks (RPN) sharing features with the detection head. One-stage detectors predict
        boxes and classes in a single pass: YOLO (You Only Look Once) divides the image into a grid and
        predicts bounding boxes directly. SSD uses multiple feature map scales for detecting objects of
        different sizes. Feature Pyramid Networks (FPN) build multi-scale feature hierarchies. YOLOv5, v7,
        and v8 achieve real-time performance with high accuracy. DETR applies transformers to detection,
        removing hand-designed components like NMS. Evaluation metrics include mAP (mean Average Precision)
        at different IoU thresholds. Applications span autonomous driving, surveillance, and medical imaging.""",
        "summary": "Object detection: R-CNN, YOLO, SSD, FPN, DETR architectures, mAP evaluation, and real-world applications.",
        "category": "Computer Vision",
        "subcategory": "Object Detection",
        "tags": ["object detection", "YOLO", "R-CNN", "FPN", "computer vision", "real-time detection"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Graph Neural Networks (GNNs)",
        "content": """Graph Neural Networks extend deep learning to graph-structured data, where entities
        (nodes) have relationships (edges). The core operation is message passing: each node aggregates
        information from its neighbors and updates its representation. Graph Convolutional Networks (GCN)
        apply convolution in spectral or spatial domain. Graph Attention Networks (GAT) weight neighbor
        contributions using attention. GraphSAGE samples and aggregates neighborhood features, enabling
        inductive learning on unseen nodes. Graph Isomorphism Networks (GIN) achieve maximum expressiveness
        among message-passing GNNs. Heterogeneous graphs handle multiple node and edge types. Graph
        Transformer combines transformer attention with graph structure. Applications include molecular
        property prediction, drug discovery, social network analysis, recommendation systems, traffic
        forecasting, and knowledge graph completion.""",
        "summary": "GNNs: message passing, GCN, GAT, GraphSAGE, expressiveness, and applications in molecular science and networks.",
        "category": "Deep Learning",
        "subcategory": "Graph Neural Networks",
        "tags": ["GNN", "graph neural networks", "message passing", "GCN", "GAT", "molecular"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Explainable AI (XAI) and Interpretability",
        "content": """Explainable AI aims to make machine learning models transparent and interpretable.
        Model-agnostic methods work with any model: LIME (Local Interpretable Model-agnostic Explanations)
        approximates predictions locally with interpretable models; SHAP (SHapley Additive exPlanations)
        attributes feature contributions using game-theoretic Shapley values. Gradient-based methods
        (Saliency Maps, Grad-CAM) identify which input pixels influence predictions. Attention weights
        provide limited interpretability in transformers. Concept-based explanations (TCAV) explain
        predictions in human-understandable concepts. Counterfactual explanations show what minimal
        changes would flip predictions. Mechanistic interpretability reverse-engineers neural network circuits.
        Evaluation metrics include faithfulness, completeness, and human-grounded evaluation.
        XAI is crucial in high-stakes domains: healthcare, finance, criminal justice, and autonomous systems.""",
        "summary": "XAI methods: LIME, SHAP, Grad-CAM, attention, counterfactuals, mechanistic interpretability for trustworthy AI.",
        "category": "AI Ethics & Safety",
        "subcategory": "Interpretability",
        "tags": ["explainable AI", "SHAP", "LIME", "Grad-CAM", "interpretability", "transparency"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Federated Learning and Privacy-Preserving ML",
        "content": """Federated Learning trains models across distributed devices without centralizing data,
        preserving privacy. Clients train locally and send only model updates (gradients or parameters)
        to a central server for aggregation. FedAvg (Federated Averaging) averages client model parameters.
        Challenges include statistical heterogeneity (non-IID data), system heterogeneity (varying devices),
        and communication efficiency. Differential privacy adds calibrated noise to gradients, providing
        mathematical privacy guarantees. Secure aggregation uses cryptographic protocols to prevent the
        server from inspecting individual updates. Split learning divides the model between client and server.
        Gradient compression reduces communication cost. Personalized federated learning adapts the
        global model to local distributions. Applications include keyboard prediction (Google), medical
        imaging, and financial fraud detection where data cannot be shared.""",
        "summary": "Federated learning: distributed training, FedAvg, differential privacy, secure aggregation, and real-world deployments.",
        "category": "Machine Learning",
        "subcategory": "Privacy & Security",
        "tags": ["federated learning", "privacy", "differential privacy", "distributed ML", "secure aggregation"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Bayesian Deep Learning and Uncertainty Estimation",
        "content": """Bayesian deep learning places probability distributions over model parameters to quantify
        uncertainty. Epistemic (model) uncertainty arises from limited data; aleatoric (data) uncertainty is
        irreducible noise. Exact Bayesian inference is intractable for neural networks; approximate methods
        include variational inference (learning parameter distributions), Monte Carlo Dropout (using dropout at
        inference as approximate Bayesian inference), and deep ensembles (training multiple models). Calibration
        measures whether predicted probabilities match actual frequencies—modern neural networks are often
        overconfident. Temperature scaling calibrates probabilities post-hoc. Gaussian Processes provide
        exact uncertainty estimates for smaller datasets. Bayesian Optimization uses surrogate models
        (typically GPs) to optimize expensive black-box functions, applied to hyperparameter tuning.
        Uncertainty estimation is critical in medical diagnosis, autonomous driving, and active learning.""",
        "summary": "Bayesian deep learning: uncertainty types, MC Dropout, ensembles, calibration, GPs, and Bayesian optimization.",
        "category": "Machine Learning",
        "subcategory": "Probabilistic ML",
        "tags": ["Bayesian learning", "uncertainty estimation", "calibration", "Gaussian processes", "Monte Carlo dropout"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Diffusion Models for Image Generation",
        "content": """Diffusion models are generative models that learn to reverse a gradual noising process.
        The forward process adds Gaussian noise to data over T steps until it becomes pure noise. The reverse
        process learns to denoise step-by-step using a neural network (typically a U-Net). Training maximizes
        a variational lower bound, simplified to predicting the noise added at each step. Denoising Diffusion
        Probabilistic Models (DDPM) achieve high-quality image synthesis. DDIM (Denoising Diffusion Implicit
        Models) enables faster sampling with fewer steps using non-Markovian processes. Latent Diffusion
        Models (LDM) operate in compressed latent space for efficiency—Stable Diffusion uses this approach.
        Classifier-free guidance allows conditioning without a separate classifier. Text-to-image models
        (DALL-E 2, Imagen, Stable Diffusion) condition generation on text embeddings. Diffusion models
        surpass GANs in diversity and training stability.""",
        "summary": "Diffusion models: forward/reverse process, DDPM, DDIM, latent diffusion, classifier-free guidance, text-to-image.",
        "category": "Generative Models",
        "subcategory": "Diffusion Models",
        "tags": ["diffusion models", "DDPM", "stable diffusion", "image generation", "generative AI"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Meta-Learning: Learning to Learn",
        "content": """Meta-learning, or learning-to-learn, trains models to adapt quickly to new tasks with
        few examples. The goal is to learn an inductive bias that generalizes across tasks. Model-Agnostic
        Meta-Learning (MAML) learns initialization parameters that can be quickly fine-tuned with a few
        gradient steps. Reptile simplifies MAML by moving toward task-specific parameters. Prototypical
        Networks embed examples and classify by nearest class prototype. Matching Networks use attention
        over support set examples. Relation Networks learn a metric for comparing query and support examples.
        Memory-augmented networks (Neural Turing Machine, MANN) use external memory for fast learning.
        Meta-learning applies to few-shot image classification, fast adaptation in RL, hyperparameter
        optimization, and neural architecture search. The distinction between meta-learning and in-context
        learning (LLMs) is an active research area.""",
        "summary": "Meta-learning: MAML, prototypical networks, few-shot learning algorithms, and applications in rapid adaptation.",
        "category": "Machine Learning",
        "subcategory": "Meta-Learning",
        "tags": ["meta-learning", "few-shot learning", "MAML", "prototypical networks", "rapid adaptation"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Neural Architecture Search (NAS)",
        "content": """Neural Architecture Search automates the design of neural network architectures.
        Early NAS used reinforcement learning (NASNet, ENAS) where a controller RNN generates architectures
        evaluated on a proxy task. Evolutionary methods evolve populations of architectures. Differentiable
        NAS (DARTS) relaxes the discrete architecture space to continuous, enabling gradient-based search.
        One-shot NAS trains a supernet and evaluates subnets. Hardware-aware NAS (MnasNet, ProxylessNAS,
        EfficientNet) optimizes for accuracy-latency tradeoffs on specific hardware. Search spaces include
        cell-based (repeating building blocks) and hierarchical designs. NAS has discovered EfficientNet
        architectures surpassing hand-designed networks at lower compute. Zero-shot NAS predicts architecture
        performance without training. Predictor-based NAS trains models to predict architecture performance.
        NAS is expensive but increasingly automated and widely used in production systems.""",
        "summary": "NAS: RL-based search, DARTS differentiable NAS, one-shot NAS, hardware-aware NAS, and EfficientNet success.",
        "category": "Deep Learning",
        "subcategory": "Neural Architecture Search",
        "tags": ["NAS", "neural architecture search", "DARTS", "EfficientNet", "AutoML"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Contrastive Learning and Self-Supervised Representation Learning",
        "content": """Contrastive learning learns representations by pulling together similar (positive) pairs
        and pushing apart dissimilar (negative) pairs without labels. SimCLR (2020) uses data augmentation
        to create positive pairs and contrastive loss over a large batch of negatives. MoCo maintains a
        momentum-updated queue of negative examples. BYOL and SimSiam achieve contrastive-like learning
        without negative pairs, using stop-gradient and momentum encoders. Barlow Twins and VICReg use
        redundancy reduction objectives. InfoNCE loss provides a lower bound on mutual information.
        CLIP (Contrastive Language-Image Pre-training) aligns image and text embeddings with contrastive
        loss on 400M image-text pairs, enabling zero-shot classification. Self-supervised pre-training
        on images with contrastive methods achieves close to supervised performance on downstream tasks,
        democratizing representation learning by removing label dependency.""",
        "summary": "Contrastive learning: SimCLR, MoCo, BYOL, CLIP, self-supervised pre-training without labels.",
        "category": "Machine Learning",
        "subcategory": "Self-Supervised Learning",
        "tags": ["contrastive learning", "self-supervised", "SimCLR", "CLIP", "representation learning"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Knowledge Distillation and Model Compression",
        "content": """Knowledge distillation compresses large teacher models into smaller student models.
        The student learns to mimic the teacher's soft output probabilities (dark knowledge) rather than
        hard labels, transferring generalization. Hinton et al. introduced temperature scaling to soften
        teacher probabilities. Intermediate feature distillation transfers hidden representations.
        Attention transfer distills attention maps. Data-free distillation generates synthetic data using
        the teacher. Quantization reduces numerical precision: post-training quantization (PTQ) quantizes
        after training; quantization-aware training (QAT) simulates quantization during training.
        Pruning removes unimportant weights: magnitude pruning, structured pruning (removing heads,
        filters), and lottery ticket hypothesis (sparse trainable subnetworks). Low-rank factorization
        decomposes weight matrices. Neural network compression is critical for edge deployment, mobile
        inference, and reducing environmental impact of large models.""",
        "summary": "Model compression: knowledge distillation, quantization (PTQ/QAT), pruning, low-rank factorization for efficient inference.",
        "category": "Machine Learning",
        "subcategory": "Model Compression",
        "tags": ["knowledge distillation", "quantization", "pruning", "model compression", "edge AI"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Retrieval-Augmented Generation (RAG)",
        "content": """Retrieval-Augmented Generation enhances LLMs with external knowledge retrieval.
        Rather than relying solely on parametric memory, RAG retrieves relevant documents from a corpus
        and conditions generation on them. The retrieval component encodes queries and documents as dense
        vectors (using models like DPR, Sentence-BERT) and finds nearest neighbors in a vector database
        (Faiss, Pinecone, Weaviate). Retrieved documents are concatenated with the query as context for
        the generator LLM. RAG improves factual accuracy, reduces hallucination, and enables up-to-date
        knowledge without retraining. Advanced RAG uses multi-step retrieval, query rewriting, re-ranking
        (cross-encoders), and iterative refinement. HyDE generates a hypothetical document then retrieves
        similar real documents. RAG is foundational for question answering, document chatbots, and
        knowledge-intensive tasks where parametric LLMs fall short.""",
        "summary": "RAG: dense retrieval, vector databases, generator conditioning, advanced RAG techniques, and practical deployments.",
        "category": "Natural Language Processing",
        "subcategory": "Information Retrieval",
        "tags": ["RAG", "retrieval augmented generation", "vector database", "dense retrieval", "LLM"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Semantic Segmentation and Scene Understanding",
        "content": """Semantic segmentation assigns a class label to every pixel in an image, enabling
        scene understanding. Fully Convolutional Networks (FCNs) replace classifier heads with convolutional
        layers for dense prediction. Encoder-Decoder architectures (U-Net, SegNet) upsample feature maps
        with skip connections preserving spatial detail. U-Net is widely used in medical image segmentation.
        DeepLab uses atrous convolutions to control resolution and Conditional Random Fields (CRFs) for
        boundary refinement. PSPNet applies Pyramid Pooling to capture global context. Feature Pyramid
        Networks enable multi-scale segmentation. Vision Transformer-based segmenters (SETR, Segmenter,
        SegFormer) apply transformers for global context. Panoptic segmentation unifies semantic and
        instance segmentation. Instance segmentation (Mask R-CNN) separates individual object instances.
        Evaluation uses mean Intersection over Union (mIoU). Applications include autonomous driving,
        medical imaging, and augmented reality.""",
        "summary": "Semantic segmentation: FCN, U-Net, DeepLab, SegFormer, panoptic segmentation, mIoU evaluation.",
        "category": "Computer Vision",
        "subcategory": "Scene Understanding",
        "tags": ["semantic segmentation", "U-Net", "DeepLab", "panoptic segmentation", "computer vision"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Multimodal Learning and Vision-Language Models",
        "content": """Multimodal learning combines information from multiple modalities (text, images, audio,
        video). Vision-language models ground textual and visual representations. CLIP (Contrastive
        Language-Image Pre-training) aligns image and text encoders via contrastive learning on 400M
        image-text pairs, enabling zero-shot classification and retrieval. BLIP and BLIP-2 support
        image captioning, VQA, and image-text retrieval. Flamingo enables few-shot visual question
        answering by interleaving visual features into a frozen LLM. GPT-4V and Claude integrate vision
        into chat interfaces. Video understanding models process temporal sequences. Audio-visual models
        combine speech and visual cues. Multimodal instruction tuning creates assistants that follow
        visual instructions. Challenges include alignment across modalities, handling missing modalities,
        and scaling to new modalities. Applications span image captioning, visual QA, visual reasoning,
        text-to-image generation, and medical image analysis.""",
        "summary": "Multimodal learning: CLIP, BLIP, Flamingo, GPT-4V, vision-language alignment, and VQA applications.",
        "category": "Multimodal AI",
        "subcategory": "Vision-Language",
        "tags": ["multimodal", "CLIP", "vision language", "VQA", "image captioning", "BLIP"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "AI Safety and Alignment",
        "content": """AI safety research ensures AI systems behave as intended and remain beneficial as
        they become more capable. Alignment problem: ensuring AI objectives match human values, which are
        complex, contextual, and sometimes contradictory. Constitutional AI (Anthropic) trains models using
        a set of principles for self-critique and revision. RLHF trains reward models on human preferences
        then optimizes policies with RL. Inverse Reward Design infers reward functions from behavior.
        Interpretability research reverse-engineers model computations to understand decision-making.
        Robustness to distribution shift ensures models work outside training distribution. Adversarial
        robustness defends against inputs crafted to fool models. Mesa-optimization concerns arise when
        learned optimizers pursue unintended objectives. Scalable oversight techniques (debate, amplification)
        supervise tasks beyond human evaluation capability. AI governance and policy frameworks address
        risks at the societal level. Red-teaming probes model vulnerabilities.""",
        "summary": "AI safety: alignment problem, RLHF, Constitutional AI, interpretability, robustness, scalable oversight.",
        "category": "AI Ethics & Safety",
        "subcategory": "AI Alignment",
        "tags": ["AI safety", "alignment", "RLHF", "Constitutional AI", "interpretability", "robustness"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Sparse Models: Mixture of Experts and Efficient Architectures",
        "content": """Sparse models activate only a subset of parameters per input, achieving efficiency
        at large scale. Mixture of Experts (MoE) routes tokens to specialized expert networks using a
        learned gating function. Switch Transformer applies MoE to transformer FFN layers, scaling to
        1.6 trillion parameters with constant inference cost per token. Expert parallelism distributes
        experts across devices. Top-k routing selects k experts per token, balancing load across experts
        with auxiliary loss. GShard and Mixtral demonstrate MoE effectiveness in language modeling.
        Sparse attention (Longformer, BigBird) applies attention to local windows for linear complexity.
        Sparse autoencoders learn disjoint features. Neural network pruning creates sparse weight matrices.
        Dynamic computation techniques (early exit, adaptive computation) allocate compute based on
        input difficulty. Efficient architectures like MobileNet, SqueezeNet, and EfficientNet optimize
        accuracy/compute tradeoffs for mobile and edge deployment.""",
        "summary": "Sparse models: MoE (Switch Transformer, Mixtral), sparse attention, dynamic computation, efficient architectures.",
        "category": "Deep Learning",
        "subcategory": "Efficient Architectures",
        "tags": ["mixture of experts", "sparse models", "MoE", "efficient AI", "transformer", "Mixtral"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Time Series Forecasting with Deep Learning",
        "content": """Time series forecasting predicts future values from historical sequences. Classical
        methods (ARIMA, exponential smoothing) model linear dependencies. RNNs and LSTMs capture nonlinear
        temporal patterns. Temporal Convolutional Networks (TCN) use dilated causal convolutions for
        efficient long-range dependencies. Transformer-based forecasters (Informer, Autoformer, PatchTST)
        adapt self-attention for time series with specialized positional encodings. N-BEATS uses backward
        and forward residual links for interpretable forecasting. N-HiTS hierarchically interpolates
        predictions at multiple resolutions. Time-series-specific foundation models (TimeGPT, Lag-Llama)
        pre-train on diverse datasets for zero-shot forecasting. Probabilistic forecasting (DeepAR,
        Temporal Fusion Transformer) outputs predictive distributions. Anomaly detection identifies
        unusual patterns. Evaluation metrics: MAE, RMSE, MAPE, CRPS. Applications: demand forecasting,
        financial prediction, weather, and IoT sensor monitoring.""",
        "summary": "Time series deep learning: LSTMs, TCN, transformer forecasters, probabilistic methods, foundation models.",
        "category": "Machine Learning",
        "subcategory": "Time Series",
        "tags": ["time series", "forecasting", "LSTM", "transformer", "probabilistic forecasting"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Autonomous Agents and Tool Use in LLMs",
        "content": """LLM-based autonomous agents combine reasoning, planning, and tool use to complete
        complex tasks. ReAct (Reasoning + Acting) interleaves thoughts and actions, grounding LLM reasoning
        in tool observations. Chain-of-Thought (CoT) prompting elicits step-by-step reasoning. Tree of
        Thoughts explores multiple reasoning paths. LLMs can use tools: web search, code execution,
        calculators, databases, and APIs. Function calling enables structured tool interaction. Multi-agent
        systems (AutoGen, CrewAI, LangGraph) coordinate specialized agents. Memory systems (episodic,
        semantic, procedural) enable persistence across interactions. Planning methods include MCTS,
        LLM-based planning, and hierarchical task decomposition. Challenges include hallucination in
        reasoning chains, error propagation, and safety guardrails for autonomous action. Agent benchmarks
        include WebArena, AgentBench, and SWE-bench for software engineering tasks.""",
        "summary": "LLM agents: ReAct, chain-of-thought, tool use, multi-agent systems, memory, planning, and agent benchmarks.",
        "category": "Natural Language Processing",
        "subcategory": "AI Agents",
        "tags": ["AI agents", "LLM", "ReAct", "tool use", "autonomous agents", "multi-agent"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Prompt Engineering and In-Context Learning",
        "content": """Prompt engineering designs inputs to elicit desired LLM behavior. Few-shot prompting
        provides input-output examples in context, enabling in-context learning without parameter updates.
        Zero-shot prompting relies on instruction following. Chain-of-Thought (CoT) prompting adds
        'Let's think step by step' to elicit reasoning. Self-Consistency samples multiple CoT paths
        and takes the majority answer. Tree of Thoughts explores branching reasoning paths. Role prompting
        assigns a persona. System prompts configure behavior. Automatic Prompt Optimization (APO) and
        OPRO use LLMs to optimize prompts. Prompt compression reduces token count while preserving meaning.
        RAG augments prompts with retrieved context. Prompt injection attacks embed malicious instructions.
        LLMs show emergent in-context learning at scale—the mechanism is debated: some see it as implicit
        Bayesian inference, others as gradient descent in the forward pass. Effective prompts are clear,
        specific, and provide relevant context.""",
        "summary": "Prompt engineering: few-shot, CoT, self-consistency, automatic optimization, and in-context learning mechanisms.",
        "category": "Natural Language Processing",
        "subcategory": "Prompt Engineering",
        "tags": ["prompt engineering", "in-context learning", "chain-of-thought", "few-shot", "LLM"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Speech Recognition and Text-to-Speech with Deep Learning",
        "content": """Automatic Speech Recognition (ASR) converts spoken audio to text. CTC (Connectionist
        Temporal Classification) enables alignment-free training of sequence-to-sequence models.
        RNN-Transducer models stream audio for real-time transcription. Attention-based encoder-decoder
        models (LAS) achieve high accuracy. Whisper (OpenAI) uses a transformer encoder-decoder trained
        on 680k hours of multilingual web audio, achieving robust transcription across languages and
        acoustic conditions. Self-supervised pre-training (wav2vec 2.0, HuBERT) learns speech representations
        from unlabeled audio. Text-to-Speech (TTS) synthesizes natural speech: Tacotron 2 generates
        mel-spectrograms from text; WaveNet and WaveGlow synthesize waveforms from spectrograms.
        VALL-E and SoundStorm enable few-shot voice cloning. Neural codec models (EnCodec) compress
        audio into discrete tokens for language modeling. Real-time streaming ASR and ultra-low latency
        TTS are key industrial requirements.""",
        "summary": "Deep learning for speech: CTC, RNN-T, Whisper ASR, wav2vec, Tacotron TTS, voice cloning, streaming systems.",
        "category": "Speech & Audio",
        "subcategory": "Speech Processing",
        "tags": ["speech recognition", "ASR", "TTS", "Whisper", "wav2vec", "voice cloning"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Recommender Systems with Deep Learning",
        "content": """Recommender systems predict user preferences for items (movies, products, content).
        Collaborative filtering leverages user-item interaction patterns: matrix factorization decomposes
        the interaction matrix into user and item latent vectors. Neural Collaborative Filtering (NCF)
        replaces dot product with neural networks. AutoRec applies autoencoders to collaborative filtering.
        Content-based filtering uses item features. Wide & Deep (Google) combines memorization and
        generalization. Deep & Cross Network captures feature interactions. Transformer-based models
        (BERT4Rec, SASRec) model sequential user behavior. Graph-based recommenders (PinSage, LightGCN)
        propagate embeddings over user-item graphs. Two-tower models efficiently retrieve candidates
        from millions of items. Multi-task learning jointly optimizes engagement, satisfaction, and
        diversity. Exploration-exploitation tradeoffs in contextual bandits handle the cold-start problem.
        Evaluation: Precision@K, Recall@K, NDCG, and A/B testing. Fairness and filter bubble concerns
        are active research areas.""",
        "summary": "Recommender systems: collaborative filtering, NCF, sequential models, graph-based, two-tower retrieval.",
        "category": "Machine Learning",
        "subcategory": "Recommender Systems",
        "tags": ["recommender systems", "collaborative filtering", "matrix factorization", "two-tower", "LightGCN"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Drug Discovery and Molecular Machine Learning",
        "content": """Machine learning accelerates drug discovery by predicting molecular properties,
        generating novel molecules, and identifying drug-target interactions. Molecular representation:
        SMILES strings, molecular graphs, 3D conformers, and fingerprints. Graph Neural Networks (GNNs)
        process molecular graphs for property prediction (solubility, toxicity, binding affinity).
        SchNet, DimeNet, and EquiFormer use geometric deep learning for 3D molecular properties.
        AlphaFold2 predicts protein 3D structure from sequence with near-experimental accuracy,
        revolutionizing structural biology. Molecular generation: REINVENT uses RL for goal-directed
        molecule generation; diffusion models (GEOM-DDPM, DiffSBDD) generate 3D molecules conditioned
        on protein pockets. Large molecular language models (ChemBERTa, Galactica) pre-train on chemical
        literature. Virtual screening with ML accelerates hit identification. Active learning guides
        experimental synthesis. AI reduces the 10-15 year drug development timeline.""",
        "summary": "Molecular ML: GNNs for properties, AlphaFold2, molecular generation, virtual screening, drug-target interaction.",
        "category": "AI Applications",
        "subcategory": "Drug Discovery",
        "tags": ["drug discovery", "molecular ML", "AlphaFold", "GNN", "protein structure", "generative chemistry"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Anomaly Detection with Machine Learning",
        "content": """Anomaly detection identifies unusual patterns deviating from normal behavior.
        Statistical methods: z-score, IQR, and CUSUM detect point anomalies. Isolation Forest isolates
        anomalies by randomly partitioning feature space—anomalies require fewer splits. Local Outlier
        Factor (LOF) measures density relative to neighbors. One-Class SVM learns a boundary around
        normal data. Autoencoder-based detection trains on normal data; high reconstruction error indicates
        anomalies. Variational Autoencoders provide probabilistic anomaly scores. LSTM-based models detect
        temporal anomalies in time series. Transformer anomaly detectors (Anomaly Transformer) use
        association discrepancy. Deep SVDD trains a compact hypersphere around normal data.
        Diffusion model-based detection uses reconstruction probability. Applications: fraud detection,
        network intrusion detection, predictive maintenance, medical diagnosis, and quality control.
        Evaluation challenges: rare anomalies, imbalanced data, and lack of labeled anomalies.""",
        "summary": "Anomaly detection: Isolation Forest, LOF, autoencoders, LSTM, transformer-based, for fraud and maintenance.",
        "category": "Machine Learning",
        "subcategory": "Anomaly Detection",
        "tags": ["anomaly detection", "outlier detection", "Isolation Forest", "autoencoder", "fraud detection"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Causal Inference and Causal Machine Learning",
        "content": """Causal inference goes beyond correlation to identify cause-effect relationships.
        Pearl's causal hierarchy: association (observational), intervention (do-calculus), and
        counterfactual reasoning. Structural Causal Models (SCMs) represent causal mechanisms as
        equations over variables and noise. Directed Acyclic Graphs (DAGs) encode causal assumptions.
        Do-calculus enables reasoning about interventions from observational data under identifiability
        conditions. Potential outcomes framework (Rubin): individual treatment effect (ITE), average
        treatment effect (ATE). Randomized controlled trials are gold standard; propensity score
        matching, instrumental variables, and difference-in-differences handle observational data.
        Causal discovery algorithms (PC, FCI, NOTEARS) learn causal graphs from data. Double Machine
        Learning and Causal Forests estimate heterogeneous treatment effects. Counterfactual explanations
        support algorithmic fairness. Causal representation learning improves out-of-distribution
        generalization. Applications: medicine, economics, policy evaluation.""",
        "summary": "Causal inference: SCMs, DAGs, do-calculus, potential outcomes, causal discovery, and causal ML applications.",
        "category": "Machine Learning",
        "subcategory": "Causal Inference",
        "tags": ["causal inference", "causal ML", "DAG", "treatment effects", "counterfactual", "Pearl"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Hyperparameter Optimization and AutoML",
        "content": """Hyperparameter optimization (HPO) searches for model configurations maximizing
        validation performance. Grid search exhaustively evaluates all combinations—prohibitively
        expensive. Random search samples configurations and outperforms grid search with equal budget.
        Bayesian Optimization builds a surrogate model (Gaussian Process or Tree-structured Parzen
        Estimator) of the objective and uses acquisition functions (EI, UCB) to select promising
        configurations. Successive Halving and ASHA (Asynchronous Successive Halving) early-terminate
        poor configurations. BOHB combines Bayesian Optimization with HyperBand. Population-Based
        Training (PBT) evolves hyperparameters during training. Neural Architecture Search (NAS)
        extends HPO to architecture design. Meta-learning warm-starts HPO using prior experiments.
        Automated Machine Learning (AutoML) pipelines (Auto-sklearn, H2O AutoML, NAS) select
        algorithms, features, and hyperparameters end-to-end. Tools: Optuna, Ray Tune, Ax, Weights & Biases.""",
        "summary": "HPO: Bayesian optimization, HyperBand, ASHA, PBT, AutoML pipelines, and practical HPO tools.",
        "category": "Machine Learning",
        "subcategory": "AutoML",
        "tags": ["hyperparameter optimization", "AutoML", "Bayesian optimization", "NAS", "Optuna"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Generative Pre-trained Transformers: GPT Family",
        "content": """GPT (Generative Pre-trained Transformer) models use unidirectional (causal) transformers
        pre-trained on large text corpora with next-token prediction. GPT-1 demonstrated transfer learning
        potential. GPT-2 showed impressive text generation, initially withheld over misuse concerns.
        GPT-3 (175B parameters) demonstrated few-shot in-context learning, enabling task performance
        without fine-tuning. InstructGPT fine-tuned GPT-3 with RLHF for instruction following, forming
        the basis of ChatGPT. GPT-4 added vision capabilities and improved reasoning. The GPT architecture
        uses masked (causal) self-attention—each token attends only to preceding tokens. Key scaling
        decisions: Chinchilla scaling laws optimize data vs. parameter balance. Open-source GPT-family
        models: LLaMA, Mistral, Falcon, Phi. Efficient inference: KV caching, speculative decoding,
        continuous batching with vLLM. GPT-family models power coding assistants, chatbots, document
        analysis, and autonomous agents.""",
        "summary": "GPT family: causal LM, in-context learning, InstructGPT/RLHF, GPT-4, scaling laws, open-source variants.",
        "category": "Natural Language Processing",
        "subcategory": "Language Models",
        "tags": ["GPT", "ChatGPT", "language models", "RLHF", "in-context learning", "scaling laws"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "BERT and Bidirectional Language Models",
        "content": """BERT (Bidirectional Encoder Representations from Transformers) pre-trains on masked
        language modeling (MLM) and next sentence prediction (NSP) using bidirectional self-attention.
        Unlike GPT, BERT sees the full context, making it powerful for understanding tasks. Masked LM
        randomly masks 15% of tokens; the model predicts them from surrounding context. Fine-tuning
        adds task-specific heads for classification, NER, QA, etc. RoBERTa removes NSP, trains longer
        with more data. ALBERT shares parameters across layers for efficiency. DeBERTa uses disentangled
        attention and relative position encoding. SpanBERT masks and predicts spans. Domain-specific
        variants: BioBERT (biomedical), LegalBERT, FinBERT. Sentence-BERT produces semantically meaningful
        sentence embeddings for similarity tasks. BERT's contextualized representations outperformed
        static word vectors across virtually all NLU benchmarks (GLUE, SuperGLUE). Despite being smaller
        than modern LLMs, BERT-family models remain competitive and efficient for classification tasks.""",
        "summary": "BERT: masked LM, bidirectional attention, fine-tuning, RoBERTa, DeBERTa, Sentence-BERT, domain variants.",
        "category": "Natural Language Processing",
        "subcategory": "Language Models",
        "tags": ["BERT", "masked language model", "RoBERTa", "Sentence-BERT", "fine-tuning", "NLU"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Point Cloud Learning for 3D Scene Understanding",
        "content": """Point clouds represent 3D scenes as unordered sets of spatial coordinates.
        Unlike images, they lack regular structure, requiring specialized architectures. PointNet applies
        shared MLPs to individual points and aggregates globally with max-pooling—it's permutation invariant
        but misses local structures. PointNet++ adds hierarchical local grouping with set abstraction layers.
        KPConv defines convolution kernels in 3D space using kernel points. VoxelNet voxelizes point clouds
        for 3D CNN processing. PointPillars organizes points into vertical columns (pillars) for fast
        BEV (bird's eye view) processing. Point-Transformer applies self-attention to point neighborhoods.
        3D object detection (PointPillars, VoxelNet, CenterPoint) is critical for autonomous driving.
        Point cloud segmentation assigns semantic labels to each point. Registration aligns multiple
        point cloud scans. Reconstruction from sparse measurements is key for LiDAR sensing.""",
        "summary": "3D point cloud learning: PointNet, PointNet++, KPConv, voxelization, 3D detection for autonomous driving.",
        "category": "Computer Vision",
        "subcategory": "3D Vision",
        "tags": ["point cloud", "3D vision", "PointNet", "LiDAR", "3D detection", "autonomous driving"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Fairness, Bias, and Ethics in Machine Learning",
        "content": """Machine learning systems can perpetuate or amplify societal biases present in training
        data. Bias sources: historical bias, representation bias (underrepresented groups), measurement bias,
        aggregation bias, and deployment shift. Fairness definitions include demographic parity (equal
        positive rates across groups), equalized odds (equal TPR and FPR), and individual fairness (similar
        individuals treated similarly). These definitions are often mutually incompatible (fairness impossibility
        theorems). Pre-processing: reweighting or resampling to balance representation. In-processing:
        fairness-constrained optimization, adversarial debiasing. Post-processing: Hardt et al. threshold
        adjustment. Counterfactual fairness evaluates if outcomes would change in a counterfactual world
        where sensitive attributes differ. Dataset documentation (datasheets) and model cards promote
        transparency. Accountability frameworks, auditing, and regulatory approaches (EU AI Act) govern
        high-risk applications. Participatory design involves affected communities.""",
        "summary": "ML fairness: bias sources, fairness definitions, impossibility theorems, debiasing techniques, regulation.",
        "category": "AI Ethics & Safety",
        "subcategory": "Fairness",
        "tags": ["fairness", "bias", "AI ethics", "demographic parity", "equalized odds", "EU AI Act"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Natural Language Generation and Text Summarization",
        "content": """Natural Language Generation (NLG) produces coherent text from structured data,
        images, or other text. Abstractive summarization paraphrases content using seq2seq models.
        Extractive summarization selects important sentences using ranking methods. BART (Bidirectional
        and Auto-Regressive Transformers) denoises corrupted text, excelling at summarization and
        translation. T5 frames all NLP tasks as text-to-text transformations. PEGASUS pre-trains on
        sentence removal for summarization. Evaluation: ROUGE measures n-gram overlap with reference;
        BERTScore uses contextual embeddings; human evaluation remains gold standard. Faithfulness
        (factual consistency) is critical—models may hallucinate plausible but incorrect summaries.
        FactCC and QuestEval measure factual consistency. Long document summarization (Legal, Scientific)
        handles context length limitations with hierarchical or sliding window approaches. LLMs with
        long context windows (128k+ tokens) increasingly handle full documents.""",
        "summary": "NLG and summarization: BART, T5, PEGASUS, ROUGE evaluation, factual consistency, long document methods.",
        "category": "Natural Language Processing",
        "subcategory": "Text Generation",
        "tags": ["NLG", "summarization", "BART", "T5", "ROUGE", "factual consistency"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Continual Learning and Catastrophic Forgetting",
        "content": """Continual (lifelong) learning trains models sequentially on new tasks without forgetting
        previous knowledge—a challenge called catastrophic forgetting where new learning overwrites old
        weights. Regularization-based methods: EWC (Elastic Weight Consolidation) penalizes changes to
        weights important for previous tasks, measured by Fisher information. SI and Online EWC are
        extensions. Replay-based methods maintain a memory buffer of previous examples (Experience Replay)
        or generate pseudo-examples using generative models (DGR). Architecture-based methods allocate
        separate parameters: Progressive Networks add lateral connections; PackNet prunes and masks;
        DEN dynamically expands the network. Parameter isolation (HAT) masks task-specific parameters.
        Gradient Episodic Memory (GEM) projects gradients to not increase previous task loss. Transformers
        pre-trained on large corpora show reduced forgetting. Evaluation protocols: task-incremental,
        class-incremental, and domain-incremental. Backward and forward transfer measure retention and
        generalization.""",
        "summary": "Continual learning: catastrophic forgetting, EWC, replay methods, progressive networks, evaluation protocols.",
        "category": "Machine Learning",
        "subcategory": "Continual Learning",
        "tags": ["continual learning", "catastrophic forgetting", "EWC", "experience replay", "lifelong learning"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Active Learning for Efficient Data Labeling",
        "content": """Active learning reduces labeling cost by querying the most informative unlabeled examples.
        The learner selects examples to label based on informativeness criteria. Query strategies:
        uncertainty sampling selects examples the model is least certain about (margin, entropy, least
        confidence). Diversity sampling selects representative unlabeled examples via core-set selection
        or clustering. Query by Committee trains an ensemble and selects examples with highest disagreement.
        Expected model change selects examples that would most change the model. Expected error reduction
        selects examples minimizing expected generalization error. Batch-mode active learning selects
        diverse batches to maximize coverage. Bayesian active learning uses posterior uncertainty
        (BALD, BatchBALD). Deep active learning combines neural networks with active selection.
        Annotation interfaces present examples for human labeling. Applications: medical imaging labeling,
        text annotation for NLP, object detection bounding boxes, and content moderation. Active learning
        often achieves equivalent performance with 50-90% fewer labels.""",
        "summary": "Active learning: query strategies (uncertainty, diversity, committee), Bayesian AL, batch-mode, and applications.",
        "category": "Machine Learning",
        "subcategory": "Active Learning",
        "tags": ["active learning", "uncertainty sampling", "data labeling", "Bayesian learning", "annotation"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Robotics and Embodied AI",
        "content": """Embodied AI develops agents that perceive and act in the physical world. Robotic learning
        combines perception, planning, and control. Imitation learning (behavior cloning) trains policies
        from expert demonstrations. DAgger (Dataset Aggregation) corrects distribution shift by querying
        the expert on states the learner visits. Inverse Reinforcement Learning infers reward functions
        from demonstrations. Model-free RL (SAC, TD3, PPO) learns motor skills through environment interaction.
        Model-based RL (PETS, MBPO) learns dynamics models for sample-efficient learning. Sim-to-real
        transfer trains in simulation and transfers to real robots via domain randomization. Transformer-based
        robot policies (RT-1, RT-2, Octo) generalize across tasks. Diffusion-based policies (Diffusion
        Policy) model action distributions as diffusion processes. Vision-language-action models ground
        natural language instructions in physical action. Challenges include sample efficiency, safety,
        and generalization to novel objects and environments.""",
        "summary": "Embodied AI: imitation learning, model-free/based RL, sim-to-real, transformer policies, VLA models.",
        "category": "AI Applications",
        "subcategory": "Robotics",
        "tags": ["robotics", "embodied AI", "imitation learning", "sim-to-real", "diffusion policy"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Vector Databases and Approximate Nearest Neighbor Search",
        "content": """Vector databases store and efficiently retrieve high-dimensional embeddings for similarity
        search. Applications: semantic search, RAG, recommender systems, and duplicate detection. Exact
        nearest neighbor search is O(n·d) brute force—prohibitive for millions of vectors. Approximate
        Nearest Neighbor (ANN) algorithms trade recall for speed. HNSW (Hierarchical Navigable Small World)
        builds a multi-layer proximity graph enabling logarithmic search time. IVF (Inverted File Index)
        clusters vectors and searches only nearby clusters. FAISS (Facebook AI Similarity Search) implements
        IVF, PQ (Product Quantization, for compression), and IVF+PQ combinations. ScaNN (Scalable Nearest
        Neighbor) uses anisotropic quantization. Vector database systems: Pinecone, Weaviate, Qdrant,
        Milvus, ChromaDB, and pgvector (PostgreSQL extension). Hybrid search combines dense vector search
        with sparse keyword search (BM25). Filtering on metadata before or after ANN search. Evaluation:
        recall@k vs. query latency tradeoff.""",
        "summary": "Vector databases: HNSW, IVF, FAISS, ANN search, Pinecone/Weaviate/Qdrant, hybrid search for RAG.",
        "category": "Information Retrieval",
        "subcategory": "Vector Search",
        "tags": ["vector database", "ANN search", "HNSW", "FAISS", "semantic search", "embeddings"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Neural Machine Translation",
        "content": """Neural Machine Translation (NMT) uses deep learning to translate text between languages.
        Sequence-to-sequence models with attention (Bahdanau, 2015) replaced phrase-based statistical MT.
        The Transformer architecture became dominant after 2017, enabling parallelization and capturing
        long-range dependencies. Pre-training multilingual models (mBERT, XLM-R, mBART, NLLB) on many
        languages enables cross-lingual transfer and zero-shot translation. Google's production system
        (GNMT) uses LSTMs with residual connections. Evaluation: BLEU score measures n-gram precision
        against reference translations; COMET uses neural networks trained on human judgments. Low-resource
        translation is challenging: data augmentation, back-translation, and multilingual pre-training help.
        Document-level translation maintains cross-sentence coherence. Terminology control ensures
        domain-specific terms are translated correctly. Real-time speech-to-speech translation combines
        ASR, NMT, and TTS. Modern LLMs achieve competitive NMT performance through in-context learning.""",
        "summary": "Neural MT: seq2seq with attention, transformer NMT, multilingual models, BLEU evaluation, low-resource strategies.",
        "category": "Natural Language Processing",
        "subcategory": "Machine Translation",
        "tags": ["machine translation", "NMT", "multilingual", "BLEU", "cross-lingual", "XLM-R"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Data-Centric AI and Dataset Engineering",
        "content": """Data-centric AI shifts focus from model architecture to data quality and quantity.
        Andrew Ng advocates systematic data improvement over model improvement. Data quality dimensions:
        accuracy, completeness, consistency, timeliness, and representativeness. Label quality:
        inter-annotator agreement (Cohen's kappa), label cleaning with Cleanlab, confident learning.
        Data augmentation for vision: flips, rotations, color jitter, CutOut, AutoAugment, RandAugment.
        For NLP: synonym replacement, back-translation, paraphrasing, EDA. Synthetic data generation
        with GANs and diffusion models, validated for downstream tasks. Data valuation: Shapley values
        for data attribution, core-set selection. Dataset documentation: datasheets for datasets, data
        cards. Data versioning with DVC. Feature engineering: domain knowledge, automated feature tools.
        Class imbalance handling: oversampling (SMOTE), undersampling, class weights. Curriculum learning
        orders training examples by difficulty. Data flywheel: production data improves models iteratively.""",
        "summary": "Data-centric AI: label quality, augmentation, synthetic data, data valuation, documentation, class imbalance.",
        "category": "Machine Learning",
        "subcategory": "Data Engineering",
        "tags": ["data-centric AI", "data quality", "data augmentation", "synthetic data", "label quality"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Mixture of Experts and Modular Neural Networks",
        "content": """Modular neural networks divide computation into specialized modules. Mixture of Experts
        (MoE) uses a gating network to route inputs to specialized expert networks. Sparse MoE activates
        only top-k experts per input, scaling model capacity without proportional compute increase.
        Switch Transformer (Fedus et al., 2021) scales to 1.6T parameters using sparse MoE in FFN layers.
        Expert parallelism in distributed training assigns experts to different devices. Load balancing
        loss prevents all inputs routing to few popular experts. Mixtral 8x7B demonstrates competitive
        dense-model performance with 8 expert FFN layers, using only 2 active per token. Soft MoE
        routes fractions of each token to multiple experts. Hierarchical MoE creates tree-structured
        routing. Modular networks: modular networks for compositional tasks, Neural Module Networks for
        visual reasoning. Task-specific adapters (MoLoRA, MoA) achieve efficient multitask learning.
        Beyond MoE: mixture of depths, mixture of architectures.""",
        "summary": "MoE and modular networks: sparse routing, Switch Transformer, Mixtral, load balancing, modular architectures.",
        "category": "Deep Learning",
        "subcategory": "Efficient Architectures",
        "tags": ["mixture of experts", "MoE", "Mixtral", "Switch Transformer", "modular networks", "sparse"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Computer Vision Transformers: ViT and Beyond",
        "content": """Vision Transformer (ViT) applies the transformer architecture to images by splitting
        them into fixed-size patches (16×16), projecting them to embeddings, and processing with standard
        transformer encoder. A classification token aggregates global information. Pre-training on large
        datasets (JFT-300M, ImageNet-21k) is critical for ViT to outperform CNNs. DeiT trains ViT on
        ImageNet alone via distillation. Swin Transformer uses hierarchical windowed attention for
        multi-scale features. BEiT and MAE pre-train ViT with masked image modeling. DINO and DINOv2
        train ViT self-supervised with self-distillation, producing strong visual features. SAM (Segment
        Anything Model) uses ViT-H encoder for universal segmentation with prompt engineering.
        Hybrid CNN-transformer architectures (ConvNeXt, CoAtNet) combine local inductive biases with
        global attention. ViTs are the backbone of modern multimodal models (CLIP, BLIP, LLaVA).""",
        "summary": "Vision Transformers: ViT, Swin, DeiT, MAE, DINO/DINOv2, SAM—architectures and pre-training for visual tasks.",
        "category": "Computer Vision",
        "subcategory": "Vision Transformers",
        "tags": ["ViT", "vision transformer", "Swin Transformer", "DINO", "MAE", "SAM"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Model Evaluation and Benchmarking",
        "content": """Rigorous evaluation is crucial for understanding model capabilities and limitations.
        Classification metrics: accuracy (misleading for imbalanced data), precision, recall, F1-score,
        AUC-ROC, AUC-PR. Regression metrics: MSE, RMSE, MAE, R². Ranking metrics: NDCG, MRR.
        Cross-validation provides robust estimates: k-fold, stratified, and nested CV. Test set leakage
        and data contamination are critical threats to validity. NLP benchmarks: GLUE, SuperGLUE,
        BIG-bench, MMLU (Massive Multitask Language Understanding), HellaSwag, TruthfulQA. Vision
        benchmarks: ImageNet, COCO, ADE20K. Evaluation harnesses: lm-evaluation-harness, EleutherAI
        eval. Calibration: ECE (Expected Calibration Error), reliability diagrams. Human evaluation:
        Elo ratings, pairwise comparison, LMSYS Chatbot Arena. Model cards document model capabilities,
        limitations, and intended use. Evaluation contamination concerns in LLM benchmarks drive
        development of new dynamic benchmarks.""",
        "summary": "ML evaluation: classification/regression metrics, cross-validation, NLP benchmarks, calibration, human eval.",
        "category": "Machine Learning",
        "subcategory": "Evaluation",
        "tags": ["model evaluation", "benchmarking", "MMLU", "AUC", "calibration", "leakage"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Production ML Systems and MLOps",
        "content": """MLOps applies DevOps practices to machine learning for reliable production deployment.
        The ML lifecycle: data collection, feature engineering, model training, evaluation, deployment,
        and monitoring. Feature stores (Feast, Tecton) provide consistent feature access across training
        and serving. Experiment tracking (MLflow, Weights & Biases) logs hyperparameters, metrics, and
        artifacts. Model registry versions and stages models. CI/CD pipelines automate training and
        deployment. Serving patterns: REST APIs, batch inference, streaming inference, edge deployment.
        Model serving frameworks: TorchServe, Triton Inference Server, BentoML, FastAPI. A/B testing
        and canary deployments control rollout risk. Monitoring: data drift (KL divergence, PSI),
        prediction drift, performance degradation, and feature importance shift. Shadow mode testing
        compares new models without serving their predictions. Data quality monitoring catches upstream
        data pipeline failures. Retraining triggers: scheduled, performance-based, or drift-based.
        Infrastructure: Kubernetes, Kubeflow, Airflow, ZenML.""",
        "summary": "MLOps: feature stores, experiment tracking, CI/CD, model serving, monitoring, drift detection, retraining.",
        "category": "AI Applications",
        "subcategory": "MLOps",
        "tags": ["MLOps", "model serving", "drift detection", "feature store", "monitoring", "CI/CD"],
        "source": "AI/ML Knowledge Base",
    },
    {
        "title": "Long Context Language Models and Memory Systems",
        "content": """Processing long documents and maintaining context across interactions requires specialized
        techniques. Transformer attention complexity is O(n²) in sequence length, limiting context window.
        Flash Attention reduces memory requirements enabling longer contexts. Positional encoding methods
        for long sequences: Rotary Position Embedding (RoPE) enables length extrapolation; ALiBi applies
        attention bias. Context window extension: YaRN and LongRoPE interpolate/modify position
        embeddings to extend pre-trained models. Models with long native contexts: Claude (200k tokens),
        Gemini 1.5 (1M tokens), Llama 3.1 (128k). Memory architectures: retrieval-augmented memory
        (RAG), recurrent memory transformers (Mamba—selective state space model), and external memory
        (Memorizing Transformer). Compressive memory summarizes past context. Conversation history
        management, summarization, and memory extraction enable multi-session memory. Hierarchical
        processing for books and codebases with summarization chains.""",
        "summary": "Long context LLMs: Flash Attention, RoPE, context extension, Mamba SSM, RAG, memory architectures.",
        "category": "Natural Language Processing",
        "subcategory": "Long Context",
        "tags": ["long context", "Flash Attention", "RoPE", "Mamba", "memory", "context window"],
        "source": "AI/ML Knowledge Base",
    },
]


class CorpusService:
    """Manages loading and indexing the document corpus."""

    async def ensure_corpus_loaded(self):
        """Load corpus if not already present in DB."""
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(func.count(Document.id)))
            count = result.scalar()

            if count == 0:
                logger.info("📚 Loading AI/ML corpus into database...")
                await self._load_corpus(db)
            else:
                logger.info(f"✅ Corpus already loaded: {count} documents")

    async def _load_corpus(self, db: AsyncSession):
        """Load all corpus documents with embeddings."""
        texts = [
            f"{doc['title']} {doc['content']}"
            for doc in AI_ML_CORPUS
        ]

        logger.info("🔢 Generating embeddings for corpus...")
        embeddings = embedding_service.encode(texts, batch_size=16)

        documents = []
        for i, (doc_data, embedding) in enumerate(zip(AI_ML_CORPUS, embeddings)):
            doc = Document(
                title=doc_data["title"],
                content=doc_data["content"],
                summary=doc_data.get("summary", ""),
                category=doc_data.get("category", "General"),
                subcategory=doc_data.get("subcategory"),
                source=doc_data.get("source", ""),
                word_count=len(doc_data["content"].split()),
                embedding_model=settings.EMBEDDING_MODEL,
            )
            doc.set_tags(doc_data.get("tags", []))
            doc.set_embedding(embedding.tolist())
            documents.append(doc)

        db.add_all(documents)
        await db.commit()
        logger.info(f"✅ Loaded {len(documents)} documents into corpus")

    async def get_stats(self) -> Dict[str, Any]:
        """Get corpus statistics."""
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(func.count(Document.id)))
            total = result.scalar()

            result = await db.execute(
                select(Document.category, func.count(Document.id))
                .group_by(Document.category)
            )
            categories = {row[0]: row[1] for row in result.fetchall()}

            result = await db.execute(select(func.avg(Document.word_count)))
            avg_words = result.scalar() or 0

            return {
                "total_documents": total,
                "total_categories": len(categories),
                "categories": categories,
                "avg_word_count": round(float(avg_words), 1),
                "embedding_model": settings.EMBEDDING_MODEL,
                "corpus_domain": settings.CORPUS_DOMAIN,
            }
