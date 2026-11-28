
import torch

def kv_cache_decode_step(
    query: torch.Tensor,
    new_key: torch.Tensor,
    new_value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_query_heads: int,
    num_kv_heads: int,
) -> dict:
    """
    Returns a dict containing:
    output: (B, Hq, D)
    new_key_cache: (B, Hkv, S+1, D)
    new_value_cache: (B, Hkv, S+1, D)
    """

    # Get dimensions
    B, Hq, D = query.shape
    _, Hkv, S, _ = key_cache.shape

    # Number of query heads handled by each KV head
    G = num_query_heads // num_kv_heads

    # Append the new key and value to the existing caches
    new_key_cache = torch.cat(
        [key_cache, new_key.unsqueeze(2)], dim=2
    )

    new_value_cache = torch.cat(
        [value_cache, new_value.unsqueeze(2)], dim=2
    )

    # Convert tensors to float32 for attention calculations
    q = query.float()
    k = new_key_cache.float()
    v = new_value_cache.float()

    # Group query heads according to their KV heads
    q = q.reshape(B, Hkv, G, D)

    # Calculate scaled dot-product attention scores
    scores = torch.einsum("bhgd,bhsd->bhgs", q, k)

    scores = scores / (D ** 0.5)

    # Apply softmax over sequence positions
    attention_weights = torch.softmax(scores, dim=-1)

    # Calculate weighted sum of values
    output = torch.einsum(
        "bhgs,bhsd->bhgd",
        attention_weights,
        v
    )

    # Restore original query-head shape and input dtype
    output = output.reshape(B, Hq, D).to(query.dtype)

    return {
        "output": output,
        "new_key_cache": new_key_cache,
        "new_value_cache": new_value_cache
    }
