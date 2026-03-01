# TextBlob Sentiment Analysis Skill

Multi-language sentiment analysis and text processing using TextBlob and SnowNLP.

## Description

This skill provides sentiment analysis, text classification, and NLP processing for both English and Chinese text. It combines TextBlob for English and SnowNLP for Chinese, with automatic language detection.

## Features

- Sentiment analysis (polarity and subjectivity)
- Language detection (English/Chinese)
- Part-of-speech tagging
- Noun phrase extraction
- Word frequency analysis
- Batch processing support
- JSON/CSV output formats

## Usage

```bash
# Analyze single text
python scripts/analyze.py --text "This product is amazing!"

# Analyze Chinese text
python scripts/analyze.py --text "这个产品真棒！" --lang zh

# Batch processing
python scripts/analyze.py --file input.txt --output results.json

# CSV output
python scripts/analyze.py --file input.txt --output results.csv --format csv
```

## Installation

```bash
pip install -r requirements.txt
python -m textblob.download_corpora
```

## Output Format

```json
{
  "text": "This is great!",
  "language": "en",
  "sentiment": {
    "polarity": 0.8,
    "subjectivity": 0.75,
    "label": "positive"
  },
  "pos_tags": [["This", "DT"], ["is", "VBZ"], ["great", "JJ"]],
  "noun_phrases": [],
  "word_count": 3
}
```

## Requirements

- Python 3.8+
- textblob
- snownlp
- langdetect
