# TextBlob Sentiment Analysis Skill

Multi-language sentiment analysis and text processing.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Analyze English text
python scripts/analyze.py --text "This product is amazing!"

# Analyze Chinese text
python scripts/analyze.py --text "这个产品真棒！"

# Batch processing
python scripts/analyze.py --file input.txt --output results.json
```

## Features

- English sentiment analysis (TextBlob)
- Chinese sentiment analysis (SnowNLP)
- Automatic language detection
- Batch processing
- JSON/CSV output

## Output Example

```json
{
  "text": "This is great!",
  "language": "en",
  "sentiment": {
    "polarity": 0.8,
    "subjectivity": 0.75,
    "label": "positive"
  }
}
```
