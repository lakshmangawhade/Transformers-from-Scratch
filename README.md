# Transformer from Scratch

A complete implementation of the Transformer architecture from the ground up using PyTorch. This project demonstrates how to build, train, and use a transformer model for machine translation tasks.

## 🚀 Overview

This project implements the Transformer architecture as described in the seminal paper "Attention Is All You Need" by Vaswani et al. The implementation includes all core components:

- **Multi-Head Self-Attention Mechanism**
- **Position-wise Feed-Forward Networks**
- **Positional Encodings**
- **Layer Normalization**
- **Residual Connections**
- **Encoder-Decoder Architecture**

## 🏗️ Architecture

### Core Components

#### 1. **Input Embeddings** (`InputEmbeddings`)
- Converts input tokens to dense vector representations
- Scales embeddings by √d_model for better training stability
- Handles source and target language vocabularies separately

#### 2. **Positional Encodings** (`PositionalEncodings`)
- Adds positional information to token embeddings using sine and cosine functions
- Enables the model to understand token positions in sequences
- Uses the formula: PE(pos, 2i) = sin(pos/10000^(2i/d_model)) and PE(pos, 2i+1) = cos(pos/10000^(2i/d_model))

#### 3. **Multi-Head Attention** (`MultiHeadAttentionBlock`)
- Implements scaled dot-product attention mechanism
- Divides attention into multiple heads for parallel processing
- Computes attention scores: Attention(Q,K,V) = softmax(QK^T/√d_k)V
- Supports both self-attention and cross-attention

#### 4. **Feed-Forward Networks** (`FeedForwardBlock`)
- Two linear transformations with ReLU activation
- Expands from d_model to d_ff and back to d_model
- Applied position-wise to each token

#### 5. **Layer Normalization** (`LayerNormalization`)
- Normalizes activations across the feature dimension
- Improves training stability and convergence
- Uses learnable parameters α (scale) and β (bias)

#### 6. **Residual Connections** (`ResidualConnection`)
- Adds input directly to output: Output = Input + Sublayer(Norm(Input))
- Helps with gradient flow in deep networks
- Applied around each sublayer

### Model Structure

```
Transformer
├── Encoder
│   ├── Input Embeddings
│   ├── Positional Encodings
│   └── N × Encoder Blocks
│       ├── Multi-Head Self-Attention
│       ├── Feed-Forward Network
│       └── Residual Connections + Layer Norm
├── Decoder
│   ├── Input Embeddings
│   ├── Positional Encodings
│   └── N × Decoder Blocks
│       ├── Multi-Head Self-Attention
│       ├── Multi-Head Cross-Attention
│       ├── Feed-Forward Network
│       └── Residual Connections + Layer Norm
└── Projection Layer
    └── Linear + Log Softmax
```

## 📁 Project Structure

```
transformer-from-scratch-main/
├── model.py              # Core transformer architecture
├── dataset.py            # Dataset handling and preprocessing
├── train.py              # Training script
├── config.py             # Configuration parameters
├── requirements.txt      # Python dependencies
├── system_check.py       # System compatibility check
├── tokenizer_en.json     # English tokenizer
├── tokenizer_it.json     # Italian tokenizer
├── runs/                 # TensorBoard logs
└── weights/              # Model checkpoints
```

## 🛠️ Installation

### Prerequisites
- Python 3.7+
- PyTorch 1.8+
- CUDA (optional, for GPU acceleration)

### Setup
1. Clone the repository:
```bash
git clone <repository-url>
cd transformer-from-scratch-main
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python system_check.py
```

## ⚙️ Configuration

The model can be configured through `config.py`:

```python
{
    "batch_size": 8,           # Training batch size
    "num_epochs": 20,          # Number of training epochs
    "lr": 10**-4,              # Learning rate
    "seq_len": 350,            # Maximum sequence length
    "d_model": 512,            # Model dimension
    "datasource": 'opus_books', # Dataset source
    "lang_src": "en",          # Source language
    "lang_tgt": "it",          # Target language
    "model_folder": "weights", # Model save directory
    "model_basename": "tmodel_", # Model filename prefix
    "preload": None,           # Preload previous model
    "tokenizer_file": "tokenizer_{0}.json", # Tokenizer file pattern
    "experiment_name": "runs/tmodel" # TensorBoard experiment name
}
```

## 🚀 Usage

### Training

1. **Start Training**:
```bash
python train.py
```

2. **Monitor Training**:
```bash
tensorboard --logdir runs/tmodel
```

3. **Resume Training**:
   - Set `"preload": "latest"` in config.py
   - Run `python train.py` again

### Model Architecture

The transformer is built using the `build_transformer` function:

```python
transformer = build_transformer(
    src_vocab_size=30000,    # Source vocabulary size
    tgt_vocab_size=30000,    # Target vocabulary size
    src_seq_len=350,         # Source sequence length
    tgt_seq_len=350,         # Target sequence length
    d_model=512,             # Model dimension
    N=6,                     # Number of encoder/decoder layers
    h=8,                     # Number of attention heads
    dropout=0.1,             # Dropout rate
    d_ff=2048                # Feed-forward dimension
)
```

## 📊 Dataset

The model is trained on the OPUS Books dataset for English-Italian translation:

- **Source Language**: English
- **Target Language**: Italian
- **Dataset**: OPUS Books (automatically downloaded)
- **Split**: 90% training, 10% validation
- **Tokenization**: Word-level with special tokens ([SOS], [EOS], [PAD], [UNK])

## 🔧 Key Features

### 1. **Efficient Attention Implementation**
- Scaled dot-product attention with proper masking
- Multi-head attention for parallel processing
- Causal masking for decoder self-attention

### 2. **Training Optimizations**
- Xavier weight initialization for faster convergence
- Label smoothing for better generalization
- Gradient clipping and dropout for regularization

### 3. **Flexible Architecture**
- Configurable number of layers, attention heads, and dimensions
- Support for different sequence lengths
- Easy modification for different tasks

### 4. **Monitoring and Logging**
- TensorBoard integration for training visualization
- Real-time loss tracking
- Validation examples during training

## 📈 Training Process

### Forward Pass
1. **Encoding**: Source text → Embeddings → Positional Encoding → Encoder layers
2. **Decoding**: Target text → Embeddings → Positional Encoding → Decoder layers
3. **Projection**: Final output → Linear layer → Log softmax

### Loss Calculation
- Cross-entropy loss with label smoothing
- Padding tokens are ignored in loss computation
- Loss is logged to TensorBoard for monitoring

### Validation
- Greedy decoding for validation examples
- Real-time translation quality assessment
- Source, target, and predicted text display

## 🎯 Performance

The model achieves reasonable translation quality after training:

- **Training Time**: ~2-4 hours on GPU (depending on hardware)
- **Memory Usage**: ~4-8GB GPU memory
- **Convergence**: Typically 15-20 epochs for good results

## 🔍 Understanding the Code

### Attention Mechanism
```python
def attention(query, key, value, mask, dropout):
    d_k = query.shape[-1]
    # Scaled dot-product attention
    attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        attention_scores.masked_fill_(mask == 0, -1e9)
    attention_scores = attention_scores.softmax(dim=-1)
    return (attention_scores @ value), attention_scores
```

### Residual Connection
```python
def forward(self, x, sublayer):
    # Pre-norm residual connection
    return x + self.dropout(sublayer(self.norm(x)))
```

## 🚧 Limitations and Future Improvements

### Current Limitations
- Word-level tokenization (subword would be better)
- Fixed sequence length
- Basic greedy decoding
- Single language pair

### Potential Improvements
- Implement subword tokenization (BPE, SentencePiece)
- Add beam search decoding
- Support for multiple language pairs
- Implement attention visualization
- Add model compression techniques

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

1. **Code Quality**: Better error handling, logging, and documentation
2. **Performance**: Optimize attention computation, memory usage
3. **Features**: Add new attention mechanisms, training techniques
4. **Evaluation**: Implement BLEU, METEOR, and other metrics

## 📚 References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original Transformer paper
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/) - Visual explanation
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html) - PyTorch reference

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- The original Transformer paper authors
- PyTorch development team
- Hugging Face for datasets and tokenizers
- The open-source machine learning community

---

**Happy Coding! 🚀**

For questions or issues, please open an issue on the repository.
