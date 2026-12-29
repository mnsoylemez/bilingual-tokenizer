# 🌍 Bilingual Hybrid Tokenizer

An approach for training balanced bilingual BPE tokenizers that provide fair representation across languages while maintaining tokenization efficiency.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 The Problem

Traditional multilingual tokenizers suffer from **tokenization unfairness**:

- **Fertility Imbalance**: Low-resource or morphologically rich languages require 2-10× more tokens than English for the same content
- **Vocabulary Bias**: High-resource languages dominate the vocabulary, leaving underrepresented languages with fragmented, inefficient tokenization
- **Training Inefficiency**: Language imbalance leads to slower convergence and poorer performance on underrepresented languages

### Real-World Impact

Illustrative example (not output of this tokenizer):

```python
# English (well-represented)
"Hello world" → ["Hello", "world"]  # 2 tokens ✅

# Turkish (underrepresented)
"Merhaba dünya" → ["Mer", "##ha", "##ba", "dün", "##ya"]  # 5 tokens ❌
```

A fertility ratio like this means:
- **Higher inference costs** for Turkish users
- **Shorter context windows** (fewer actual words fit)
- **Worse model performance** on Turkish tasks

## 💡 My Solution: Hybrid Frozen Vocabulary

The goal is a **hybrid frozen vocabulary approach**. The current code implements part of it:

### What the code does today

1. **Language-Specific Core Vocabularies**: Trains a monolingual BPE tokenizer per language and extracts the most frequent tokens of each. They are saved to `core_tokens.json` together with their overlap.
2. **Balanced Learning**: Trains the final BPE tokenizer on an alpha-sampled mix of the two corpora.

### What is not implemented yet

- **Freezing the core tokens**: The core vocabularies are not forced into the final vocabulary. The final tokenizer is a standard BPE tokenizer trained on the sampled corpus; the core tokens are only reported. There is therefore no guaranteed per-language vocabulary budget.
- **`balance_ratio`**: The setting exists in `BilingualConfig` but is not used.

### Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Language 1 Corpus          Language 2 Corpus           │
│  (e.g., English)            (e.g., Turkish)            │
└────────┬──────────────────────────────┬────────────────┘
         │                              │
         ▼                              ▼
    ┌────────┐                     ┌────────┐
    │ BPE    │                     │ BPE    │
    │ 10K    │                     │ 10K    │
    └────┬───┘                     └───┬────┘
         │                             │
         ▼                             ▼
    ┌─────────┐                   ┌─────────┐
    │ Top 2K  │                   │ Top 2K  │
    │ Core    │                   │ Core    │
    └────┬────┘                   └────┬────┘
         │                             │
         └─────────┬───────────────────┘
                   │
                   ▼
         ┌──────────────────┐
         │ Core Vocab       │
         │ (~4K tokens)     │
         │ Saved, not frozen│
         └────────┬─────────┘
                  │
      ┌───────────▼──────────┐
      │ Alpha-Sampled        │
      │ Balanced Corpus      │
      │ (ratio set by alpha) │
      └───────────┬──────────┘
                  │
                  ▼
         ┌────────────────┐
         │ Final BPE      │
         │ 32K tokens     │
         │ Plain BPE      │
         └────────────────┘
```

## 🔬 Research Foundation

Alpha sampling follows the exponentially smoothed language sampling used for multilingual models such as mBERT and mT5.

### Design Goals

These are the aims of the approach. They have not been measured in this repository, and the freezing step they rely on is not implemented yet:

- **Preserve linguistic structure** of each language
- **Keep representation** for frequent tokens of both languages
- **Enable cross-lingual transfer** through shared tokens
- **Balance fertility** across languages

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

`tokenizers` must be below 1.0: version 1.0 removed the training module this project uses.

### Basic Usage

```bash
python bilingual_tokenizer.py \
    --lang1-corpus english_corpus.txt \
    --lang2-corpus turkish_corpus.txt \
    --lang1-name English \
    --lang2-name Turkish \
    --vocab-size 32000 \
    --lang1-core 2000 \
    --lang2-core 2000 \
    --alpha 0.7 \
    --output-dir output/
```

### Python API

```python
from bilingual_tokenizer import BilingualTokenizerTrainer, BilingualConfig

# Configure training
config = BilingualConfig(
    lang1_corpus="data/english.txt",
    lang2_corpus="data/turkish.txt",
    lang1_name="English",
    lang2_name="Turkish",
    total_vocab_size=32000,
    lang1_core_size=2000,
    lang2_core_size=2000,
    alpha=0.7,  # Alpha sampling parameter
    output_dir="output/",
)

# Train tokenizer
trainer = BilingualTokenizerTrainer(config)
tokenizer = trainer.train()

# Use tokenizer
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file("output/tokenizer.json")

# Tokenize text
output = tokenizer.encode("Hello world! Merhaba dünya!")
print(output.tokens)
```

## 📊 Performance Metrics

The trainer automatically generates comprehensive analysis:

### Fertility Analysis
- **Fertility**: tokens per word (lower is better)
- **Characters per Token**: compression efficiency
- **Rough guide** (not a result measured with this project): English ~1.3, Turkish ~2.0-2.5

### Vocabulary Distribution
- **Language-dominant tokens**: primarily used in one language
- **Shared tokens**: used in both languages

### Core Vocabulary Analysis
- **Core size**: number of core tokens extracted for each language
- **Overlap**: core tokens the two languages have in common

## 🎛️ Configuration Options

### Vocabulary Sizing

```python
total_vocab_size=32000,    # Total vocabulary (typical: 32K-64K)
lang1_core_size=2000,      # Core tokens for language 1
lang2_core_size=2000,      # Core tokens for language 2
```

**Note:** The core sizes change what is written to `core_tokens.json` and the reported overlap. They do not change the final tokenizer, because the core tokens are not frozen into it (see above).

### Alpha Sampling

```python
alpha=0.7,  # Range: 0-1.0
```

**Effect** (shares for a corpus pair with a 10:1 line ratio):
- `alpha=1.0`: Natural corpus proportions (91% / 9%)
- `alpha=0.7`: Moderate balancing (83% / 17%), the default
- `alpha=0.5`: Stronger balancing (76% / 24%)
- `alpha=0.0`: Equal shares (50% / 50%)

**Formula:** `p(L) = (n(L)/N)^α / Σ(n(L')/N)^α`

The sampled corpus has about twice as many lines as the smaller corpus, split between the languages by these shares (capped at each corpus size). With `alpha` above 0 the smaller language therefore contributes only part of its lines.

### Balance Ratio

```python
balance_ratio=0.5,  # 0.5 = 50-50 split
```

This setting is accepted by `BilingualConfig` but is not used by the code yet; the ratio is determined by `alpha` only.

## 📈 Output Files

```
output/
├── tokenizer.json           # HuggingFace tokenizer (ready to use)
├── vocabulary.json          # Full vocabulary with IDs
├── core_tokens.json         # Core tokens per language + overlap
├── analysis_report.json     # Detailed metrics (machine-readable)
└── ANALYSIS.md             # Human-readable analysis report
```

### Example Analysis Report

The layout below is illustrative; the numbers are placeholders, not measured results.

```markdown
# Bilingual Tokenizer Analysis Report

## Fertility Metrics

### English
- Fertility: 1.32 tokens/word ✅
- Characters per Token: 4.85

### Turkish
- Fertility: 2.18 tokens/word ✅
- Characters per Token: 3.92

## Vocabulary Distribution

- English-dominant tokens: 12,458 (38.9%)
- Turkish-dominant tokens: 11,234 (35.1%)
- Shared tokens: 8,308 (26.0%)

## Core Vocabulary

- English core: 2,000 tokens
- Turkish core: 2,000 tokens
- Overlap: 342 tokens (17.1%)
```

## 🔧 Advanced Usage

### Custom Corpus Sampling

```python
# Oversample low-resource language
config = BilingualConfig(
    lang1_corpus="high_resource.txt",  # 1M lines
    lang2_corpus="low_resource.txt",   # 100K lines
    alpha=0.5,  # Stronger balancing
)
```

### Multi-Script Languages

```python
# Latin + Cyrillic example
config = BilingualConfig(
    lang1_corpus="english.txt",
    lang2_corpus="russian.txt",
    lang1_name="English",
    lang2_name="Russian",
    lang1_core_size=3000,
    lang2_core_size=3000,
)
```

### Domain-Specific Tokenizers

```python
# Medical domain example
config = BilingualConfig(
    lang1_corpus="medical_en.txt",
    lang2_corpus="medical_tr.txt",
    total_vocab_size=50000,  # Larger vocab for domain terms
    lang1_core_size=5000,
    lang2_core_size=5000,
)
```

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- [ ] Support for 3+ languages
- [ ] Automatic alpha parameter tuning
- [ ] Visualization tools for vocabulary analysis
- [ ] Integration with popular training frameworks
- [ ] Benchmark suite for fertility testing

## 📚 Citation

If you use this tokenizer in your research, please cite:

```bibtex
@software{bilingual_tokenizer,
  author = {[M. Nurhan Söylemez]},
  title = {Bilingual Hybrid Tokenizer: Balanced Bilingual BPE Tokenization},
  year = {2026},
  url = {https://github.com/mnsoylemez/bilingual-tokenizer}
}
```

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.
