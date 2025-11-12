import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Config ---
INPUT_CSV = "reports/eval_report_detailed.csv"
OUT_DIR = "reports/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# --- Load data ---
df = pd.read_csv(INPUT_CSV)
# ensure numeric
df['similarity'] = pd.to_numeric(df['similarity'], errors='coerce')
df['latency'] = pd.to_numeric(df['latency'], errors='coerce')

# Convert similarity to percentage for plotting
df['Similarity (%)'] = df['similarity'] * 100

# Create shortened labels for readability in plots
def short_label(q, max_len=60):
    q = q.replace('\n', ' ').strip()
    if len(q) <= max_len:
        return q
    return q[:max_len-3].rsplit(' ', 1)[0] + '...'
df['label'] = df['question'].apply(lambda x: short_label(x, max_len=60))

# Sort by similarity or latency if desired (optional)
# df = df.sort_values(by='Similarity (%)', ascending=False)

# Set style
sns.set(style="whitegrid", context="paper")

# 1) Similarity bar chart
plt.figure(figsize=(10, 6))
sns.barplot(x='Similarity (%)', y='label', data=df, orient='h')
plt.xlabel('Semantic Similarity (%)')
plt.ylabel('')
plt.title('Semantic Similarity between Generated and Expected Answers')
plt.xlim(0, 100)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/similarity_bar.png", dpi=300)
plt.close()

# 2) Latency bar chart
plt.figure(figsize=(10, 6))
sns.barplot(x='latency', y='label', data=df, orient='h')
plt.xlabel('Latency (seconds)')
plt.ylabel('')
plt.title('Response Latency per Query')
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/latency_bar.png", dpi=300)
plt.close()

# 3) Combined dual-axis chart (Similarity % vs Latency)
fig, ax1 = plt.subplots(figsize=(11, 6))
ax1.bar(df['label'], df['Similarity (%)'], alpha=0.7)
ax1.set_ylabel('Similarity (%)')
ax1.set_ylim(0, 100)
ax1.set_xticklabels(df['label'], rotation=45, ha='right')
ax1.set_xlabel('Question (truncated)')
ax1.set_title('Similarity (%) and Latency (s) per Query')

ax2 = ax1.twinx()
ax2.plot(df['label'], df['latency'], color='black', marker='o', linewidth=2, label='Latency (s)')
ax2.set_ylabel('Latency (seconds)')

fig.tight_layout()
fig.savefig(f"{OUT_DIR}/combined_similarity_latency.png", dpi=300)
plt.close()

# 4) Scatter plot to show correlation (Similarity vs Latency)
plt.figure(figsize=(8,6))
sns.scatterplot(x='latency', y='Similarity (%)', data=df, s=80)
plt.xlabel('Latency (seconds)')
plt.ylabel('Similarity (%)')
plt.title('Similarity vs Latency (each test case)')
for i, txt in enumerate(df['label']):
    plt.annotate(i+1, (df['latency'].iat[i], df['Similarity (%)'].iat[i]), textcoords="offset points", xytext=(4,2), ha='left', fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/similarity_vs_latency_scatter.png", dpi=300)
plt.close()

# 5) Save summary statistics
summary = {
    'avg_similarity_pct': df['Similarity (%)'].mean(),
    'avg_latency_s': df['latency'].mean(),
    'max_similarity_pct': df['Similarity (%)'].max(),
    'min_latency_s': df['latency'].min(),
    'num_tests': len(df)
}
pd.Series(summary).to_csv(f"{OUT_DIR}/summary_stats.csv")

print("Plots saved to:", OUT_DIR)
print("Summary stats saved to:", f"{OUT_DIR}/summary_stats.csv")
