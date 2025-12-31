import numpy as np
import math

class Transformer:
    """Complete Transformer Model."""
    
    def __init__(self, num_layers, 
                 d_model, num_heads, d_ff, 
                 input_vocab_size, target_vocab_size, 
                 max_seq_len=5000, dropout_rate=0.1):

        self. d_model = d_model
        self.num_layers = num_layers
        
        # Embeddings (simplified as random matrices)
        self.encoder_embedding = np.random.randn(input_vocab_size, d_model) * 0.01
        self.decoder_embedding = np.random.randn(target_vocab_size, d_model) * 0.01
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        
        # Encoder layers
        self.encoder_layers = [
            EncoderLayer(d_model, num_heads, d_ff, dropout_rate) 
            for _ in range(num_layers)
        ]
        
        # Decoder layers
        self.decoder_layers = [
            DecoderLayer(d_model, num_heads, d_ff, dropout_rate) 
            for _ in range(num_layers)
        ]
        
        # Final linear layer
        self.final_layer = np.random.randn(d_model, target_vocab_size) * 0.01
    
    def create_look_ahead_mask(self, size):
        """Create mask for decoder self-attention."""
        mask = np.triu(np.ones((size, size)), k=1)
        return mask == 0
    
    def encode(self, x, mask=None):
        """Encoder forward pass."""
        # Embedding lookup
        x = self.encoder_embedding[x]
        x *= math.sqrt(self.d_model)
        x = self.pos_encoding.forward(x)
        
        for layer in self.encoder_layers:
            x = layer.forward(x, mask)
        
        return x
    
    def decode(self, x, enc_output, look_ahead_mask=None, padding_mask=None):
        """Decoder forward pass."""
        # Embedding lookup
        x = self.decoder_embedding[x]
        x *= math.sqrt(self.d_model)
        x = self.pos_encoding.forward(x)
        
        for layer in self. decoder_layers:
            x = layer.forward(x, enc_output, look_ahead_mask, padding_mask)
        
        return x
    
    def forward(self, encoder_input, decoder_input, enc_mask=None, dec_mask=None):
        """Full transformer forward pass."""
        # Create look-ahead mask for decoder
        seq_len = decoder_input.shape[1]
        look_ahead_mask = self.create_look_ahead_mask(seq_len)
        
        # Encode
        enc_output = self.encode(encoder_input, enc_mask)
        
        # Decode
        dec_output = self.decode(decoder_input, enc_output, look_ahead_mask, dec_mask)
        
        # Final linear layer to get logits
        logits = np.matmul(dec_output, self.final_layer)
        
        return logits

