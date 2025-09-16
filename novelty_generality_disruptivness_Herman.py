import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import os

try:
    # Load and clean data
    file_path = r"C:\Users\kherman\Dropbox\2-AI-Greentech\RnR\csv\top1000_FV7.csv"
    print("Loading data...")
    df = pd.read_csv(file_path)
    print(f"Original data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    # Clean data
    df = df[df['subcategory'] != 'Not_relevant'].dropna(subset=['subcategory'])
    df['year'] = df['year'].astype(int)
    print(f"After cleaning: {df.shape}")

    # Get unique patents
    unique_patents = df.drop_duplicates(subset=['patent_id']).copy()
    print(f"Unique patents: {len(unique_patents)}")

    # Check for required columns
    required_cols = ['forward_citation_count', 'recency_ratio', 'IPC', 'category', 'subcategory']
    missing_cols = [col for col in required_cols if col not in unique_patents.columns]
    if missing_cols:
        print(f"Missing columns: {missing_cols}")
        exit()

    # Calculate metrics
    print("Calculating metrics...")

    # Cap citations at 95th percentile
    citation_95th = unique_patents['forward_citation_count'].quantile(0.95)
    unique_patents['forward_citation_count_capped'] = unique_patents['forward_citation_count'].clip(0, citation_95th)

    # Generality
    max_citations = unique_patents['forward_citation_count_capped'].max()
    unique_patents['generality'] = np.log1p(unique_patents['forward_citation_count_capped']) / np.log1p(
        max_citations + 1)
    unique_patents['generality'] = unique_patents['generality'] * (0.5 + unique_patents['recency_ratio'] * 0.5)
    unique_patents['generality'] = unique_patents['generality'].clip(0, 1)

    # Novelty
    unique_patents['novelty'] = 0.0
    for year in unique_patents['year'].unique():
        year_patents = unique_patents[unique_patents['year'] == year]
        if len(year_patents) == 0:
            continue
        ipc_counts = Counter(year_patents['IPC'].astype(str))
        total_year = len(year_patents)
        for idx, row in year_patents.iterrows():
            try:
                ipc_freq = ipc_counts[str(row['IPC'])] / total_year
                unique_patents.at[idx, 'novelty'] = 1 / (1 + ipc_freq * 3)
            except:
                unique_patents.at[idx, 'novelty'] = 0.5

    # Disruptiveness
    unique_patents['patent_age'] = 2024 - unique_patents['year']
    unique_patents['disruptiveness'] = (
                                               unique_patents['recency_ratio'] *
                                               np.log1p(unique_patents['forward_citation_count_capped']) /
                                               np.log1p(unique_patents['patent_age'] + 1)
                                       ) / 5
    unique_patents['disruptiveness'] = unique_patents['disruptiveness'].clip(0, 1)

    # Overall quality
    unique_patents['overall_quality'] = (
            unique_patents['generality'] * 0.33 +
            unique_patents['novelty'] * 0.33 +
            unique_patents['disruptiveness'] * 0.34
    )

    print("Metrics calculated successfully!")


    def create_grouped_bars(group_col, title, filename):
        try:
            # Get top 10 by overall quality
            top_10 = unique_patents.groupby(group_col)['overall_quality'].mean().sort_values(ascending=False).head(10)
            print(f"\nTop 10 {group_col}:")
            for i, (name, score) in enumerate(top_10.items(), 1):
                print(f"  {i}. {name}: {score:.3f}")

            # Calculate metrics for top 10
            metrics_data = []
            for group in top_10.index:
                group_data = unique_patents[unique_patents[group_col] == group]
                metrics_data.append([
                    group_data['generality'].mean(),
                    group_data['novelty'].mean(),
                    group_data['disruptiveness'].mean()
                ])

            # Create grouped bar chart
            fig, ax = plt.subplots(figsize=(16, 8))

            x = np.arange(len(top_10))
            width = 0.25

            metrics = np.array(metrics_data)
            ax.bar(x - width, metrics[:, 0], width, label='Generality', color='#ff7f0e')
            ax.bar(x, metrics[:, 1], width, label='Novelty', color='#2ca02c')
            ax.bar(x + width, metrics[:, 2], width, label='Disruptiveness', color='#d62728')

            ax.set_xlabel(group_col.title())
            ax.set_ylabel('Average Score (0-1)')
            ax.set_title(title)
            ax.set_xticks(x)
            ax.set_xticklabels([str(name)[:30] for name in top_10.index], rotation=45, ha='right')
            ax.legend()
            ax.set_ylim(0, 1)

            plt.tight_layout()
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✅ Created: {filename}")

        except Exception as e:
            print(f"❌ Error creating {group_col} chart: {e}")


    # Create output directory
    output_dir = r"C:\Users\kherman\OneDrive - aus.edu\Desktop"
    os.makedirs(output_dir, exist_ok=True)

    # Create charts
    create_grouped_bars('category', 'Patent Quality Metrics: Top 10 Categories',
                        f'{output_dir}/grouped_bars_categories.png')
    create_grouped_bars('subcategory', 'Patent Quality Metrics: Top 10 Subcategories',
                        f'{output_dir}/grouped_bars_subcategories.png')

    print("\n✅ All charts created successfully!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()