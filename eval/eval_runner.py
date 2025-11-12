import requests
import json
import time
import pandas as pd
from eval_utils import semantic_similarity, compute_metrics

# Load config
with open("eval/eval_config.json", "r") as f:
    config = json.load(f)

API_URL = config["api_url"]
TEST_CASES = config["test_cases"]

results = []

print("\n🔍 Starting Evaluation of Zender AI Backend...\n")

for i, case in enumerate(TEST_CASES, 1):
    question = case["question"]
    expected = case["expected_answer"]

    payload = {"prompt": question}

    print(f"[{i}] Testing: {question}")
    start = time.time()
    try:
        response = requests.post(API_URL, data=payload, timeout=120)
        latency = round(time.time() - start, 2)
        
        if response.status_code == 200:
            ai_answer = response.json().get("response", "")
            sim = semantic_similarity(ai_answer, expected)
            results.append({
                "question": question,
                "expected": expected,
                "generated": ai_answer,
                "similarity": sim,
                "latency": latency
            })
            print(f"✅ success | sim={sim:.2f} | latency={latency}s")
        else:
            print(f"❌ failed | status={response.status_code}")
    except Exception as e:
        print(f"⚠ error: {e}")

print("\n📊 Generating Report...")

df, summary = compute_metrics(results)
report_path = "reports/eval_report.csv"
df.to_csv(report_path, index=False)

print(f"\n✅ Evaluation Complete! Results saved to {report_path}")
print(f"Average Similarity: {summary['mean_similarity']:.2f}")
print(f"Average Latency: {summary['mean_latency']:.2f}s")
print(f"Total Tests: {summary['test_count']}")
