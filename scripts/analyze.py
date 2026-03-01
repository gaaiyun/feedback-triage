#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TextBlob Sentiment Analysis Script
Multi-language sentiment analysis with automatic language detection
"""

import argparse
import json
import sys
from pathlib import Path

try:
    from textblob import TextBlob
    from snownlp import SnowNLP
    from langdetect import detect
except ImportError as e:
    print(f"Error: Missing required package. Run: pip install -r requirements.txt")
    print(f"Details: {e}")
    sys.exit(1)


def detect_language(text):
    """Detect text language"""
    try:
        lang = detect(text)
        return 'zh' if lang in ['zh-cn', 'zh-tw'] else 'en'
    except:
        return 'en'


def analyze_english(text):
    """Analyze English text using TextBlob"""
    blob = TextBlob(text)
    
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    
    if polarity > 0.1:
        label = "positive"
    elif polarity < -0.1:
        label = "negative"
    else:
        label = "neutral"
    
    return {
        "text": text,
        "language": "en",
        "sentiment": {
            "polarity": round(polarity, 3),
            "subjectivity": round(subjectivity, 3),
            "label": label
        },
        "pos_tags": blob.tags[:10],
        "noun_phrases": list(blob.noun_phrases)[:5],
        "word_count": len(blob.words)
    }


def analyze_chinese(text):
    """Analyze Chinese text using SnowNLP"""
    s = SnowNLP(text)
    
    sentiment_score = s.sentiments
    
    if sentiment_score > 0.6:
        label = "positive"
    elif sentiment_score < 0.4:
        label = "negative"
    else:
        label = "neutral"
    
    return {
        "text": text,
        "language": "zh",
        "sentiment": {
            "score": round(sentiment_score, 3),
            "label": label
        },
        "keywords": s.keywords(5),
        "word_count": len(s.words)
    }


def analyze_text(text, lang=None):
    """Analyze text with automatic or specified language"""
    if not text or not text.strip():
        return {"error": "Empty text"}
    
    if lang is None:
        lang = detect_language(text)
    
    if lang == 'zh':
        return analyze_chinese(text)
    else:
        return analyze_english(text)


def batch_analyze(file_path, output_path=None, output_format='json'):
    """Batch analyze texts from file"""
    results = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                result = analyze_text(line)
                results.append(result)
    
    if output_path:
        if output_format == 'csv':
            save_csv(results, output_path)
        else:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to: {output_path}")
    else:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    
    return results


def save_csv(results, output_path):
    """Save results to CSV"""
    import csv
    
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        if not results:
            return
        
        fieldnames = ['text', 'language', 'sentiment_label']
        if results[0]['language'] == 'en':
            fieldnames.extend(['polarity', 'subjectivity'])
        else:
            fieldnames.append('sentiment_score')
        
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for r in results:
            row = {
                'text': r['text'],
                'language': r['language'],
                'sentiment_label': r['sentiment']['label']
            }
            if r['language'] == 'en':
                row['polarity'] = r['sentiment']['polarity']
                row['subjectivity'] = r['sentiment']['subjectivity']
            else:
                row['sentiment_score'] = r['sentiment']['score']
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description='TextBlob Sentiment Analysis')
    parser.add_argument('--text', type=str, help='Text to analyze')
    parser.add_argument('--file', type=str, help='Input file (one text per line)')
    parser.add_argument('--output', type=str, help='Output file path')
    parser.add_argument('--format', choices=['json', 'csv'], default='json', help='Output format')
    parser.add_argument('--lang', choices=['en', 'zh'], help='Force language (auto-detect if not specified)')
    
    args = parser.parse_args()
    
    if args.text:
        result = analyze_text(args.text, args.lang)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.file:
        batch_analyze(args.file, args.output, args.format)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
