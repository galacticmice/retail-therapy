import ast
import pandas as pd

meta_path = 'data/raw/meta_Home_and_Kitchen.json'

print("Parsing metadata file...")
metadata_rows = []
with open(meta_path, 'r', encoding='utf-8') as f:
    for line in f:
        try:
            item = ast.literal_eval(line.strip())
            asin = item.get('asin')
            title = item.get('title')
            if asin and title:
                metadata_rows.append({'parent_asin': asin, 'title': title})
        except Exception:
            continue

meta_df = pd.DataFrame(metadata_rows)
print(f"Successfully loaded {len(meta_df):,} product titles.")

print("\nLoading interaction dataset...")
data_path = 'data/processed/events_dataset.parquet'
df = pd.read_parquet(data_path)

print("Filtering for Home and Kitchen category...")
home_df = df[df['category'].str.contains('Home', case=False, na=False)]

print("\nMerging interaction data with product metadata...")
merged_home_df = home_df.merge(meta_df, on='parent_asin', how='inner')

print("\n--- Top 5 Most Interacted Products in Home & Kitchen ---")
top_products_named = merged_home_df['title'].value_counts().head(5)
for title, count in top_products_named.items():
    print(f"- {title} ({count:,} interactions)")

print("\n--- Analyzing Next-Purchase Transitions for Top Products ---")

merged_home_df = merged_home_df.sort_values(['user_id', 'timestamp'])

merged_home_df['next_title'] = merged_home_df.groupby('user_id')['title'].shift(-1)

target_product = "Lodge L8SK3 Pre-Seasoned Cast-Iron Skillet, 10.25-inch"
print(f"\nAnalyzing what users buy immediately after: '{target_product}'")

target_purchases = merged_home_df[
    (merged_home_df['title'] == target_product) & 
    (merged_home_df['next_title'].notna())
]

next_purchases_counts = target_purchases['next_title'].value_counts().head(5)

print("\nTop 5 subsequent items purchased next:")
for next_title, count in next_purchases_counts.items():
    print(f"  -> {next_title} ({count} times)")

import matplotlib.pyplot as plt
import seaborn as sns

next_purchases_counts = target_purchases['next_title'].value_counts().head(5)

short_labels = [title[:40] + "..." if len(title) > 40 else title for title in next_purchases_counts.index]

plt.figure(figsize=(10, 5))
sns.barplot(x=next_purchases_counts.values, y=short_labels, palette='Blues_r')

plt.title(f"Top Next Purchases After:\n'{target_product[:50]}...'", fontsize=11, fontweight='bold', pad=15)
plt.xlabel("Number of Subsequent Purchases", fontsize=10)
plt.ylabel("Next Product Purchased", fontsize=10)
plt.tight_layout()

output_path = 'data/processed/skillet_transitions_bar.png'
plt.savefig(output_path, dpi=300)
print(f"\nTransition bar chart successfully saved to {output_path}")
plt.show()
