import numpy as np
import math

class PositionalEncoding:
    """Sinusoidal Positional Encoding."""
    
    def __init__(self, d_model, max_seq_len=5000):
        self.d_model = d_model
        self.encoding = self._create_encoding(max_seq_len, d_model)
    
    def _create_encoding(self, max_seq_len, d_model):
        position = np.arange(max_seq_len)[: , np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        
        encoding = np.zeros((max_seq_len, d_model))
        encoding[:, 0::2] = np.sin(position * div_term)
        encoding[:, 1::2] = np.cos(position * div_term)
        
        return encoding
    
    def forward(self, x):
        seq_len = x.shape[1]
        return x + self.encoding[:seq_len, :]