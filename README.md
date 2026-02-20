# NLP Named Entity Recognition Project

**Author:** Giovanni Contento  
**Course:** Natural Language Processing  
**Date:** January 2025

Implementation and comparison of two Named Entity Recognition (NER) systems using the IOB tagging scheme on the CoNLL-2003 dataset.

## 📋 Project Overview

This project implements two state-of-the-art approaches for Named Entity Recognition (NER):

1. **RNN-based NER Model**: LSTM-based sequence tagger with word embeddings
2. **Fine-tuned BERT NER Model**: Pre-trained BERT with classification head for token tagging

Both models identify four types of named entities:
- **PER**: Person names
- **ORG**: Organizations
- **LOC**: Locations  
- **MISC**: Miscellaneous entities

Using the **IOB (Inside-Outside-Beginning) tagging scheme**:
- `B-X`: Beginning of entity type X
- `I-X`: Inside (continuation) of entity type X
- `O`: Outside any entity (not an entity)

## 🎯 Task Description

Given a sequence of tokens, the models predict entity tags for each token. For example:

**Input**: `['EU', 'rejects', 'German', 'call', 'to', 'boycott', 'British', 'lamb', '.']`  
**Output**: `['B-ORG', 'O', 'B-MISC', 'O', 'O', 'O', 'B-MISC', 'O', 'O']`

This identifies "EU" as an organization, "German" and "British" as miscellaneous entities.

## 📁 Project Structure

```
NLP_NER_Project/
├── README.md                      # Project documentation
├── projet-2025.ipynb              # Main Jupyter notebook with implementations
└── conll03-iob-pos.json.gz        # CoNLL-2003 dataset (train/valid/test splits)
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch transformers scikit-learn numpy pandas jupyter
```

### Dataset

The project uses the **CoNLL-2003 dataset**, formatted as JSON with train/validation/test splits:
- **Training set**: ~14,000 sentences
- **Validation set**: ~3,500 sentences  
- **Test set**: ~3,500 sentences

Each sample contains:
```python
{
    'tokens': ['EU', 'rejects', 'German', ...],
    'tags': ['B-ORG', 'O', 'B-MISC', ...]
}
```

### Running the Notebook

```bash
cd NLP_NER_Project
jupyter notebook projet-2025.ipynb
```

## 🏗️ Model Architectures

### 1. LSTM-based NER Model

**Architecture:**
```
Input tokens → BERT Tokenizer → Embedding Layer → LSTM Layer → Feed-Forward → Softmax → Tag probabilities
```

**Components:**
- **Embedding Layer**: Maps token IDs to dense vectors
- **LSTM Layer**: Captures sequential dependencies and context
- **Feed-Forward Layer**: Projects LSTM output to tag space (9 classes)

**Key Features:**
- Uses BERT tokenizer for sub-word tokenization (no OOV tokens)
- Bidirectional LSTM for better context capture
- Special tokens (padding, [CLS], [SEP]) assigned tag ID -100 (ignored in loss)

### 2. BERT-based NER Model

**Architecture:**
```
Input tokens → BERT Tokenizer → Pre-trained BERT → Token Classification Head → Softmax → Tag probabilities
```

**Components:**
- **BERT Layer**: Pre-trained transformer encoder (frozen or fine-tuned)
- **Classification Head**: Linear layer mapping BERT embeddings to tag space

**Key Features:**
- Leverages pre-trained contextual embeddings
- Fine-tuning strategy: update BERT weights or freeze and train only classification head
- Superior performance on entity boundary detection

## 📊 Tag Set

The model predicts one of 9 possible tags per token:

| Tag ID | Tag Name | Description |
|--------|----------|-------------|
| 0 | O | Outside any entity |
| 1 | B-LOC | Beginning of location |
| 2 | I-LOC | Inside location |
| 3 | B-ORG | Beginning of organization |
| 4 | I-ORG | Inside organization |
| 5 | B-PER | Beginning of person |
| 6 | I-PER | Inside person |
| 7 | B-MISC | Beginning of miscellaneous |
| 8 | I-MISC | Inside miscellaneous |

## 🔧 Implementation Details

### Data Preprocessing

1. **Tokenization**: BERT's WordPiece tokenizer splits words into sub-words
2. **Label Alignment**: Original word-level labels are aligned with sub-word tokens
3. **Special Tokens**: `[CLS]`, `[SEP]`, and padding tokens receive label -100 (ignored)

Example:
```
Word:     ['playing']
Tokens:   ['play', '##ing']
Original: ['B-PER']
Aligned:  ['B-PER', 'I-PER']  # Continuation uses I- tag
```

### Training Strategy

- **Loss Function**: CrossEntropyLoss (ignores label -100)
- **Optimizer**: AdamW with weight decay
- **Learning Rate**: 2e-5 (BERT), 1e-3 (LSTM)
- **Batch Size**: 16-32
- **Epochs**: 3-5 for BERT, 10-20 for LSTM

### Evaluation Metrics

1. **Token-Level Accuracy**: Percentage of correctly predicted tags
2. **Entity-Level F1 Score**: Precision and recall on detected entities
   - **Precision**: What fraction of predicted entities are correct?
   - **Recall**: What fraction of true entities are detected?
   - **F1**: Harmonic mean of precision and recall

Entity-level metrics are more important than token accuracy for real-world NER applications.

## 📈 Expected Results

**Typical Performance on CoNLL-2003:**

| Model | Token Accuracy | Entity F1 Score |
|-------|----------------|-----------------|
| LSTM | ~95-97% | ~85-88% |
| BERT | ~98-99% | ~90-93% |

BERT typically outperforms LSTM due to:
- Pre-trained contextual embeddings
- Better handling of rare entities
- Superior boundary detection

## 🔍 Key Challenges

1. **Sub-word Tokenization**: Aligning word-level labels with sub-word tokens
2. **Boundary Detection**: Distinguishing B- vs I- tags correctly
3. **Rare Entities**: Handling entities not seen in training
4. **Special Tokens**: Properly masking padding and special tokens in loss computation
5. **Class Imbalance**: Most tokens are 'O', few are entity tags

## 📚 References

- **CoNLL-2003 Dataset**: [Tjong Kim Sang & De Meulder (2003)](https://aclanthology.org/W03-0419/)
- **BERT**: [Devlin et al. (2019)](https://arxiv.org/abs/1810.04805)
- **Named Entity Recognition**: [Lample et al. (2016)](https://arxiv.org/abs/1603.01360)
- **Transformers Library**: [Hugging Face](https://huggingface.co/docs/transformers/)

## 🎯 Possible Improvements

- **Conditional Random Fields (CRF)**: Add CRF layer on top for better tag sequence modeling
- **Data Augmentation**: Generate synthetic training examples
- **Ensemble Methods**: Combine LSTM and BERT predictions
- **Domain Adaptation**: Fine-tune on domain-specific data
- **Multi-task Learning**: Joint training with POS tagging or dependency parsing

---

**License:** MIT  
**Contact:** For questions or contributions, please open an issue.
