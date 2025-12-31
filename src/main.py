
# Demo usage
if __name__ == "__main__":
    # Hyperparameters
    NUM_LAYERS = 6
    D_MODEL = 512
    NUM_HEADS = 8
    D_FF = 2048
    INPUT_VOCAB_SIZE = 10000
    TARGET_VOCAB_SIZE = 10000
    MAX_SEQ_LEN = 100
    
    # Create transformer
    transformer = Transformer(
        num_layers=NUM_LAYERS,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        input_vocab_size=INPUT_VOCAB_SIZE,
        target_vocab_size=TARGET_VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN
    )
    
    # Example input (batch_size=2, seq_len=10)
    encoder_input = np.random.randint(0, INPUT_VOCAB_SIZE, (2, 10))
    decoder_input = np.random.randint(0, TARGET_VOCAB_SIZE, (2, 8))
    
    # Forward pass
    output = transformer.forward(encoder_input, decoder_input)
    
    print("Transformer Architecture Prototype")
    print("=" * 50)
    print(f"Model Configuration:")
    print(f"  - Layers: {NUM_LAYERS}")
    print(f"  - Model dimension: {D_MODEL}")
    print(f"  - Attention heads: {NUM_HEADS}")
    print(f"  - Feed-forward dimension: {D_FF}")
    print(f"  - Input vocab size: {INPUT_VOCAB_SIZE}")
    print(f"  - Target vocab size: {TARGET_VOCAB_SIZE}")
    print(f"\nInput shapes:")
    print(f"  - Encoder input: {encoder_input.shape}")
    print(f"  - Decoder input: {decoder_input.shape}")
    print(f"\nOutput shape: {output.shape}")
    print(f"  (batch_size, decoder_seq_len, target_vocab_size)")