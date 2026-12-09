import torch
import torch.nn as nn
from rl4co.utils.ops import gather_by_index


class TSPDLInitEmbedding(nn.Module):
    def __init__(self, embed_dim, linear_bias=True, node_dim: int = 4):
        # node_dim = 4 : x, y, demand, draft_limit
        super(TSPDLInitEmbedding, self).__init__()
        self.init_embed = nn.Linear(node_dim, embed_dim, bias=linear_bias)
        self.depot_embed = nn.Linear(2, embed_dim, bias=linear_bias)

    def forward(self, td):
        depot, ports = td["locs"][:, :1, :], td["locs"][:, 1:, :]
        demand_sum = td["demand"].sum(dim=-1, keepdim=True)  # [B, 1]
        demand, draft_limit = (td["demand"][:, 1:] / demand_sum).unsqueeze(-1), (td["draft_limit"][:, 1:] / demand_sum).unsqueeze(-1)
        # [B, 1, 2]->[B, 1, embed_dim], [B, n, 4]->[B, n, embed_dim]
        depot_embedding = self.depot_embed(depot)
        node_embeddings = self.init_embed(torch.cat([ports, demand, draft_limit], dim=-1))
        return torch.cat([depot_embedding, node_embeddings], dim=-2)


class TSPDLContext(nn.Module):
    """Decoder context for TSPDL: [h_{current node} ; g_t] projected back to R^d.

    The dynamic state g_t is the normalized current load, which is what turns
    the fixed encoder embeddings into step-dependent decisions.
    """

    def __init__(self, embed_dim, linear_bias=True):
        super(TSPDLContext, self).__init__()
        self.embed_dim = embed_dim
        step_context_dim = embed_dim + 1
        self.project_context = nn.Linear(step_context_dim, embed_dim, bias=linear_bias)

    def _cur_node_embedding(self, embeddings, td):
        """Get embedding of current node"""
        cur_node_embedding = gather_by_index(embeddings, td["current_node"].clone())  # [B, S, h]
        return cur_node_embedding

    def _state_embedding(self, embeddings, td):
        demand_sum = td["demand"].sum(dim=-1)  # [B,] or [B, S]
        state_embedding = (td["current_load"] / demand_sum).unsqueeze(-1)  # [B, 1] or [B, S, 1]
        return state_embedding

    def forward(self, embeddings, td):
        cur_node_embedding = self._cur_node_embedding(embeddings, td)
        state_embedding = self._state_embedding(embeddings, td)
        step_context_embedding = torch.cat([cur_node_embedding, state_embedding], dim=-1)
        return self.project_context(step_context_embedding)


class TSPTWInitEmbedding(nn.Module):
    def __init__(self, embed_dim, linear_bias=True, node_dim: int = 4, tw_normalize=True, loc_scalar=1.0):
        # node_dim = 4 : x, y, tw_early, tw_late, temporarily service time is set to zero for all customers
        super(TSPTWInitEmbedding, self).__init__()
        self.init_embed = nn.Linear(node_dim, embed_dim, bias=linear_bias)
        self.depot_embed = nn.Linear(2, embed_dim, bias=linear_bias)
        self.tw_normalize = tw_normalize
        self.loc_scalar = loc_scalar

    def forward(self, td):
        depot, customers = td["locs"][:, :1, :], td["locs"][:, 1:, :]
        time_windows = td["time_windows"][:, 1:] / td["time_windows"][:, :1, 1:] if self.tw_normalize else td["time_windows"][:, 1:]

        depot, customers, time_windows = depot / self.loc_scalar, customers / self.loc_scalar, time_windows / self.loc_scalar

        # [B, 1, 2]->[B, 1, embed_dim], [B, n, 4]->[B, n, embed_dim]
        depot_embedding = self.depot_embed(depot)
        node_embeddings = self.init_embed(torch.cat([customers, time_windows], dim=-1))
        return torch.cat([depot_embedding, node_embeddings], dim=-2)


class TSPTWContext(nn.Module):
    """Decoder context for TSPTW. See ``TSPDLContext``; the dynamic state g_t is
    the normalized current time instead of the current load.
    """

    def __init__(self, embed_dim, linear_bias=True, tw_normalize=True):
        super(TSPTWContext, self).__init__()
        self.embed_dim = embed_dim
        step_context_dim = embed_dim + 1
        self.project_context = nn.Linear(step_context_dim, embed_dim, bias=linear_bias)
        self.tw_normalize = tw_normalize

    def _cur_node_embedding(self, embeddings, td):
        """Get embedding of current node"""
        cur_node_embedding = gather_by_index(embeddings, td["current_node"].clone())  # [B, S, h]
        return cur_node_embedding

    def _state_embedding(self, embeddings, td):
        curr_time = td["current_time"].unsqueeze(-1)  # [B, 1] or [B, S, 1]
        state_embedding = curr_time / td["time_windows"][..., 0, 1:] if self.tw_normalize else curr_time
        return state_embedding

    def forward(self, embeddings, td):
        cur_node_embedding = self._cur_node_embedding(embeddings, td)
        state_embedding = self._state_embedding(embeddings, td)
        step_context_embedding = torch.cat([cur_node_embedding, state_embedding], dim=-1)
        return self.project_context(step_context_embedding)
