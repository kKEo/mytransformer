import numpy as np
import math

class DecoderLayer:
    """Single Transformer Decoder Layer."""
    
    def __init__(self, d_model, num_heads, d_ff, dropout_rate=0.1):
        self.masked_mha = MultiHeadAttention(d_model, num_heads)
        self.cross_mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        self.dropout_rate = dropout_rate
    
    def forward(self, x, enc_output, look_ahead_mask=None, padding_mask=None):
        # Masked multi-head self-attention
        attn1, _ = self.masked_mha.forward(x, x, x, look_ahead_mask)
        x = self.norm1.forward(x + attn1)
        
        # Cross-attention with encoder output
        attn2, _ = self.cross_mha.forward(x, enc_output, enc_output, padding_mask)
        x = self.norm2.forward(x + attn2)
        
        # Feed-forward
        ffn_output = self. ffn.forward(x)
        x = self.norm3.forward(x + ffn_output)
        
        return x