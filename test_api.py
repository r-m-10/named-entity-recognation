"""
Test script for the NER API
Run this after starting the Flask server
"""

import requests
import json

API_URL = "http://localhost:5000"

def test_health():
    print("Testing health endpoint...")
    response = requests.get(f"{API_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}\n")

def test_prediction(text):
    print(f"Testing prediction for: '{text}'")
    response = requests.post(
        f"{API_URL}/predict",
        json={"text": text},
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status: {response.status_code}")
    result = response.json()
    
    print("\nEntities found:")
    for entity in result.get('entities', []):
        print(f"  - {entity['text']:<20} ({entity['type']})")
    
    print("\nToken-level predictions:")
    for token in result.get('tokens', []):
        print(f"  {token['token']:<15} -> {token['label']}")
    print("\n" + "="*60 + "\n")

def main():
    print("="*60)
    print("NER API Test Suite")
    print("="*60 + "\n")
    
    # Test health
    test_health()
    
    # Test predictions
    test_sentences = [
        "Barack Obama was born in Hawaii",
        "Apple Inc is located in Cupertino California",
        "The Eiffel Tower is in Paris France",
        "Microsoft CEO Satya Nadella announced new products",
        "Amazon opened a new office in Seattle Washington"
    ]
    
    for sentence in test_sentences:
        test_prediction(sentence)

if __name__ == "__main__":
    main()
