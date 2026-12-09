from .env_embeddings import (
    TSPDLInitEmbedding,
    TSPDLContext,
    TSPTWInitEmbedding,
    TSPTWContext,
)
from rl4co.models import AttentionModelPolicy
from rl4co.models.nn.env_embeddings.dynamic import StaticEmbedding


class TSPDLPolicy(AttentionModelPolicy):
    """Attention-model policy for TSPDL (encoder + pointer decoder)."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_encoder_layers: int = 6,
        num_heads: int = 8,
        normalization: str = "instance",
        feedforward_hidden: int = 512,
        env_name: str = "tsptw",
        use_graph_context: bool = False,
        init_embedding: TSPDLInitEmbedding = None,
        context_embedding: TSPDLContext = None,
        **kwargs,
    ):
        if init_embedding is None:
            init_embedding = TSPDLInitEmbedding(embed_dim=embed_dim)
        if context_embedding is None:
            context_embedding = TSPDLContext(embed_dim=embed_dim)

        dynamic_embedding = StaticEmbedding(embed_dim=embed_dim)

        super(TSPDLPolicy, self).__init__(
            embed_dim=embed_dim,
            num_encoder_layers=num_encoder_layers,
            num_heads=num_heads,
            normalization=normalization,
            feedforward_hidden=feedforward_hidden,
            env_name=env_name,
            use_graph_context=use_graph_context,
            init_embedding=init_embedding,
            context_embedding=context_embedding,
            dynamic_embedding=dynamic_embedding,
            **kwargs,
        )


class TSPTWPolicy(AttentionModelPolicy):
    """Attention-model policy for TSPTW (encoder + pointer decoder)."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_encoder_layers: int = 6,
        num_heads: int = 8,
        normalization: str = "instance",
        feedforward_hidden: int = 512,
        env_name: str = "tsptw",
        use_graph_context: bool = False,
        init_embedding: TSPTWInitEmbedding = None,
        context_embedding: TSPTWContext = None,
        **kwargs,
    ):
        if init_embedding is None:
            init_embedding = TSPTWInitEmbedding(embed_dim=embed_dim)
        if context_embedding is None:
            context_embedding = TSPTWContext(embed_dim=embed_dim)

        dynamic_embedding = StaticEmbedding(embed_dim=embed_dim)

        super(TSPTWPolicy, self).__init__(
            embed_dim=embed_dim,
            num_encoder_layers=num_encoder_layers,
            num_heads=num_heads,
            normalization=normalization,
            feedforward_hidden=feedforward_hidden,
            env_name=env_name,
            use_graph_context=use_graph_context,
            init_embedding=init_embedding,
            context_embedding=context_embedding,
            dynamic_embedding=dynamic_embedding,
            **kwargs,
        )