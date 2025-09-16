import pandas as pd
import numpy as np
import requests
import time
import os
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='patent_citation_analysis.log'
)


class LargeScalePatentCitationAnalyzer:
    """
    A methodologically rigorous implementation for large-scale patent forward citation analysis
    with optimized performance characteristics for datasets exceeding 10,000 patents.
    """

    def __init__(self, data_path, output_dir, batch_size=100, api_key=None):
        self.data_path = data_path
        self.output_dir = output_dir
        self.batch_size = batch_size
        self.api_key = api_key
        self.data = None
        self.results = []
        self.detailed_citations = []
        self.progress_save_frequency = 50

        # Ensure output directory exists
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            logging.info(f"Created output directory: {output_dir}")
        else:
            logging.info(f"Using existing output directory: {output_dir}")

        # PatentsView API configuration
        self.api_endpoint = "https://api.patentsview.org/patents/query"
        self.api_headers = {"Content-Type": "application/json"}
        if api_key:
            self.api_headers["X-Api-Key"] = api_key

        # Checkpoint file paths for resumable processing
        self.checkpoint_dir = os.path.join(output_dir, "checkpoints")
        if not os.path.exists(self.checkpoint_dir):
            os.makedirs(self.checkpoint_dir)
        self.processed_patents_file = os.path.join(self.checkpoint_dir, "processed_patents.json")
        self.processed_patents = self._load_processed_patents()

    def _load_processed_patents(self):
        """Load set of already processed patents for resumable execution"""
        if os.path.exists(self.processed_patents_file):
            with open(self.processed_patents_file, 'r') as f:
                return set(json.load(f))
        return set()

    def _save_processed_patents(self):
        """Save set of processed patents to enable resumable execution"""
        with open(self.processed_patents_file, 'w') as f:
            json.dump(list(self.processed_patents), f)

    def load_data(self):
        """Load patent data from CSV file with validation"""
        logging.info(f"Loading data from {self.data_path}")
        try:
            # Add error handling for file encoding issues
            try:
                self.data = pd.read_csv(self.data_path)
            except UnicodeDecodeError:
                logging.info("UTF-8 encoding failed, trying with latin-1 encoding")
                self.data = pd.read_csv(self.data_path, encoding='latin-1')

            logging.info(f"Loaded {len(self.data)} patents with columns: {', '.join(self.data.columns)}")

            # Debug log sample rows from the dataset
            sample_size = min(5, len(self.data))
            sample_records = self.data.head(sample_size).to_dict('records')
            logging.info(f"Sample data (first {sample_size} rows): {json.dumps(sample_records, default=str)}")

            # Validate required columns
            if 'patent_id' not in self.data.columns:
                raise ValueError("Dataset must contain a 'patent_id' column")

            # Remove duplicates if any
            if self.data['patent_id'].duplicated().any():
                logging.warning(
                    f"Found {self.data['patent_id'].duplicated().sum()} duplicate patent IDs. Removing duplicates.")
                self.data = self.data.drop_duplicates(subset=['patent_id'])

            # Filter already processed patents if resuming
            if self.processed_patents:
                original_count = len(self.data)
                self.data = self.data[~self.data['patent_id'].astype(str).isin(self.processed_patents)]
                logging.info(
                    f"Resuming analysis. Filtered out {original_count - len(self.data)} already processed patents.")

            return self.data
        except Exception as e:
            logging.error(f"Error loading data: {e}")
            logging.error(f"Exception details: {type(e).__name__}: {e}")
            raise

    def fetch_forward_citations(self, patent_id):
        """
        Fetch forward citations for a patent from PatentsView API with pagination
        to get ALL citations, not just the first page
        """
        all_citations = []
        page = 1
        per_page = 100  # Maximum allowed by the API
        has_more = True

        while has_more:
            query = {
                "q": {"_and": [{"cited_patent_number": patent_id}]},
                "f": ["patent_number", "patent_title", "patent_date", "assignee_organization"],
                "o": {"per_page": per_page, "page": page}
            }

            # Implement robust retry mechanism with exponential backoff
            max_retries = 5
            base_delay = 1  # seconds

            for attempt in range(max_retries):
                try:
                    response = requests.post(self.api_endpoint, json=query, headers=self.api_headers)

                    if response.status_code == 200:
                        data = response.json()

                        # Defensive check to ensure correct data structure
                        if not isinstance(data, dict):
                            logging.warning(f"Unexpected API response format for patent {patent_id}: {type(data)}")
                            return all_citations

                        patents = data.get("patents", [])
                        all_citations.extend(patents)

                        # Check if we need to paginate for more results
                        total_count = data.get("total_patent_count", 0)
                        if len(all_citations) >= total_count or len(patents) < per_page:
                            has_more = False
                        else:
                            page += 1
                            # Add a small delay between pages to be nice to the API
                            time.sleep(0.5)

                        # Break out of retry loop on success
                        break

                    elif response.status_code == 429:  # Rate limit
                        # Calculate delay with exponential backoff and jitter
                        delay = base_delay * (2 ** attempt) + np.random.uniform(0, 1)
                        logging.warning(
                            f"Rate limit hit for patent {patent_id}, page {page}. Retrying after {delay:.2f}s")
                        time.sleep(delay)

                    elif response.status_code >= 500:  # Server error
                        delay = base_delay * (2 ** attempt) + np.random.uniform(0, 0.5)
                        logging.warning(
                            f"Server error ({response.status_code}) for patent {patent_id}, page {page}. Retrying after {delay:.2f}s")
                        time.sleep(delay)

                    else:
                        logging.warning(
                            f"API error ({response.status_code}) for patent {patent_id}, page {page}: {response.text}")
                        # Brief pause before retry
                        time.sleep(base_delay)

                except requests.exceptions.RequestException as e:
                    logging.warning(f"Request exception for patent {patent_id}, page {page}: {e}")
                    # Calculate delay with exponential backoff
                    delay = base_delay * (2 ** attempt) + np.random.uniform(0, 1)
                    time.sleep(delay)

                except Exception as e:
                    logging.warning(f"Unexpected exception for patent {patent_id}, page {page}: {e}")
                    time.sleep(base_delay)

            # If we've exhausted all retries for a page, exit pagination loop
            if attempt == max_retries - 1:
                logging.warning(
                    f"Failed to fetch citations for patent {patent_id}, page {page} after {max_retries} attempts")
                has_more = False

        logging.info(f"Retrieved {len(all_citations)} total citations for patent {patent_id}")
        return all_citations

    def process_patent_batch(self, patent_batch, max_workers=10):
        """Process a batch of patents to retrieve and analyze forward citations"""
        patent_ids = patent_batch['patent_id'].astype(str).tolist()

        # Fetch citations in parallel
        logging.info(f"Fetching forward citations for batch of {len(patent_ids)} patents...")
        citation_data = {}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Map patent IDs to futures
            future_to_patent = {executor.submit(self.fetch_forward_citations, pid): pid for pid in patent_ids}

            # Process results as they complete
            for future in tqdm(future_to_patent, total=len(patent_ids), desc="Fetching citations"):
                patent_id = future_to_patent[future]
                try:
                    citing_patents = future.result()
                    # Critical fix: Ensure we always have a list, even if result is None
                    citation_data[patent_id] = citing_patents if citing_patents is not None else []
                except Exception as e:
                    logging.error(f"Error processing patent {patent_id}: {e}")
                    citation_data[patent_id] = []

        # Process citation data into metrics
        batch_results = []
        batch_detailed_citations = []

        for patent_id, citations in citation_data.items():
            # Get patent data from original dataset
            patent_row = patent_batch[patent_batch['patent_id'].astype(str) == patent_id]

            # Skip if patent data not found
            if patent_row.empty:
                logging.warning(f"Patent {patent_id} not found in dataset. Skipping.")
                continue

            # Basic citation metrics
            citation_count = len(citations)

            # Extract years if available
            citation_years = []
            for citation in citations:
                if 'patent_date' in citation and citation['patent_date']:
                    try:
                        year = int(citation['patent_date'].split('-')[0])
                        citation_years.append(year)
                    except (ValueError, IndexError):
                        pass

            # Calculate time-based metrics if we have years
            citation_span = max(citation_years) - min(citation_years) if citation_years and len(
                citation_years) > 1 else 0
            recency_ratio = sum(1 for y in citation_years if y >= 2015) / max(1,
                                                                              len(citation_years)) if citation_years else 0

            # Create result row with all original metadata
            result = {}

            # Add all metadata from original dataset
            for col in patent_row.columns:
                result[col] = patent_row[col].iloc[0]

            # Add citation metrics
            result.update({
                'forward_citation_count': citation_count,
                'citation_span_years': citation_span,
                'recency_ratio': recency_ratio
            })

            # Calculate age-adjusted citation counts if year data available
            if 'year' in patent_row.columns:
                patent_year = patent_row['year'].iloc[0]
                if isinstance(patent_year, (int, float)) and not pd.isna(patent_year):
                    current_year = datetime.now().year
                    patent_age = max(1, current_year - int(patent_year))  # Ensure minimum age of 1
                    result['patent_age'] = patent_age
                    result['citations_per_year'] = citation_count / patent_age

            batch_results.append(result)

            # Save detailed citation data
            for citation in citations:
                citation_entry = {
                    'cited_patent_id': patent_id,
                    'citing_patent_id': citation.get('patent_number', ''),
                    'citing_title': citation.get('patent_title', ''),
                    'citing_date': citation.get('patent_date', ''),
                    'citing_assignee': citation.get('assignee_organization', [''])[0] if isinstance(
                        citation.get('assignee_organization', []), list) else ''
                }
                batch_detailed_citations.append(citation_entry)

            # Mark as processed
            self.processed_patents.add(patent_id)

        return batch_results, batch_detailed_citations

    def analyze_entire_dataset(self, max_workers=10, resume=True):
        """Analyze forward citations for the entire dataset with batch processing"""
        if self.data is None:
            self.load_data()

        if len(self.data) == 0:
            logging.info("No patents to process (dataset empty or all patents already processed)")
            return pd.DataFrame()

        total_patents = len(self.data)
        logging.info(f"Starting analysis of {total_patents} patents with batch size {self.batch_size}")

        # Process patents in batches
        batches = [self.data.iloc[i:i + self.batch_size] for i in range(0, len(self.data), self.batch_size)]

        for batch_idx, batch in enumerate(batches):
            logging.info(f"Processing batch {batch_idx + 1}/{len(batches)} ({len(batch)} patents)")

            # Process current batch
            batch_results, batch_detailed_citations = self.process_patent_batch(batch, max_workers)

            # Accumulate results
            self.results.extend(batch_results)
            self.detailed_citations.extend(batch_detailed_citations)

            # Save progress periodically and on last batch
            if (batch_idx + 1) % self.progress_save_frequency == 0 or batch_idx == len(batches) - 1:
                self._save_intermediate_results()
                self._save_processed_patents()

            # Log progress
            patents_processed = min((batch_idx + 1) * self.batch_size, total_patents)
            logging.info(
                f"Progress: {patents_processed}/{total_patents} patents processed ({patents_processed / total_patents * 100:.1f}%)")

        # Convert accumulated results to DataFrame
        if not self.results:
            logging.warning("No results generated. Check for API or processing errors.")
            return pd.DataFrame()

        results_df = pd.DataFrame(self.results)

        # Save final results
        self._save_final_results(results_df)

        logging.info(
            f"Analysis complete. Processed {len(results_df)} patents with {sum(results_df['forward_citation_count'])} total citations.")

        return results_df

    def _save_intermediate_results(self):
        """Save intermediate results to prevent data loss during long processing"""
        if self.results:
            # Save intermediate citation metrics
            intermediate_df = pd.DataFrame(self.results)
            intermediate_path = os.path.join(self.checkpoint_dir, "intermediate_citation_metrics.csv")
            intermediate_df.to_csv(intermediate_path, index=False)

        if self.detailed_citations:
            # Save intermediate detailed citations
            detailed_df = pd.DataFrame(self.detailed_citations)
            detailed_path = os.path.join(self.checkpoint_dir, "intermediate_detailed_citations.csv")
            detailed_df.to_csv(detailed_path, index=False)

        logging.info(
            f"Saved intermediate results: {len(self.results)} patents with {len(self.detailed_citations)} detailed citations")

    def _save_final_results(self, results_df):
        """Save final analysis results"""
        # Save citation metrics
        output_path = os.path.join(self.output_dir, "patent_forward_citations.csv")
        results_df.to_csv(output_path, index=False)
        logging.info(f"Citation metrics saved to {output_path}")

        # Save detailed citations
        if self.detailed_citations:
            detailed_df = pd.DataFrame(self.detailed_citations)
            detailed_path = os.path.join(self.output_dir, "patent_detailed_citations.csv")
            detailed_df.to_csv(detailed_path, index=False)
            logging.info(f"Detailed citation data saved to {detailed_path}")

        # Save network data
        self._save_network_data(results_df)

    def _save_network_data(self, results_df):
        """Generate and save citation network data"""
        # Create nodes file for network visualization
        nodes = []

        # Get patent IDs and citation counts
        for _, row in results_df.iterrows():
            patent_id = row['patent_id']
            citation_count = row['forward_citation_count']

            # Add node with all available metadata
            node = {
                'id': patent_id,
                'weight': citation_count,
                'label': patent_id
            }

            # Add available metadata
            for col in ['IPC', 'year', 'flag_patent', 'raw_country', 'citations_per_year']:
                if col in row and not pd.isna(row[col]):
                    node[col] = row[col]

            nodes.append(node)

        # Save as CSV
        nodes_df = pd.DataFrame(nodes)
        nodes_path = os.path.join(self.output_dir, "patent_citation_network.csv")
        nodes_df.to_csv(nodes_path, index=False)
        logging.info(f"Network node data saved to {nodes_path}")

        # Create edges file if we have detailed citations
        if self.detailed_citations:
            edges_df = pd.DataFrame(self.detailed_citations)[['citing_patent_id', 'cited_patent_id', 'citing_date']]
            edges_path = os.path.join(self.output_dir, "patent_citation_edges.csv")
            edges_df.to_csv(edges_path, index=False)
            logging.info(f"Network edge data saved to {edges_path}")

    def generate_summary_statistics(self, results_df):
        """Generate and save summary statistics of citation patterns"""
        summary = {}

        # Check if results DataFrame is valid and has the expected columns
        if results_df is None or len(results_df) == 0:
            logging.warning("No results available to generate statistics")
            summary['total_patents'] = 0
            summary['error'] = "No results data available"
            return summary

        # Check if forward_citation_count column exists
        if 'forward_citation_count' not in results_df.columns:
            logging.warning("Missing forward_citation_count column in results")

            # Add basic stats without citation counts
            summary['total_patents'] = len(results_df)
            summary['columns_available'] = list(results_df.columns)
            summary['error'] = "Citation count data not available"

            # Save summary statistics
            summary_path = os.path.join(self.output_dir, "citation_summary_statistics.json")
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2)

            logging.info(f"Limited summary statistics saved to {summary_path}")
            return summary

        # Basic citation statistics
        citation_counts = results_df['forward_citation_count']
        summary['total_patents'] = len(results_df)
        summary['total_citations'] = int(citation_counts.sum())
        summary['mean_citations'] = float(citation_counts.mean())
        summary['median_citations'] = float(citation_counts.median())
        summary['max_citations'] = int(citation_counts.max())

        # Patents with zero citations
        zero_citations = (citation_counts == 0).sum()
        summary['zero_citation_patents'] = int(zero_citations)
        summary['zero_citation_percentage'] = float(zero_citations / len(results_df) * 100)

        # Create citation distribution histogram
        citation_bins = [0, 1, 2, 3, 4, 5, 10, 20, 50, 100, int(citation_counts.max())]
        hist, bin_edges = np.histogram(citation_counts, bins=citation_bins)

        citation_distribution = []
        for i in range(len(hist)):
            bin_start = bin_edges[i]
            bin_end = bin_edges[i + 1]
            bin_label = f"{int(bin_start)}-{int(bin_end - 1)}" if bin_start != bin_end - 1 else f"{int(bin_start)}"
            citation_distribution.append({
                "range": bin_label,
                "count": int(hist[i]),
                "percentage": float(hist[i] / len(results_df) * 100)
            })

        summary['citation_distribution'] = citation_distribution

        # Citations by IPC class if available
        if 'IPC' in results_df.columns:
            ipc_stats = results_df.groupby('IPC')['forward_citation_count'].agg(['mean', 'count']).reset_index()
            ipc_stats = ipc_stats.sort_values('mean', ascending=False)
            summary['citations_by_ipc'] = ipc_stats.head(10).to_dict('records')

        # Citations by year if available
        if 'year' in results_df.columns:
            year_stats = results_df.groupby('year')['forward_citation_count'].agg(['mean', 'count']).reset_index()
            summary['citations_by_year'] = year_stats.to_dict('records')

        # Save summary statistics
        summary_path = os.path.join(self.output_dir, "citation_summary_statistics.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        logging.info(f"Summary statistics saved to {summary_path}")
        return summary


# Main function to run the analysis - this should be outside the class definition
if __name__ == "__main__":
    data_path = r"C:\Users\kherman\Dropbox\2-AI-Greentech\DATASET_FV11.csv"  # Your actual data file path
    output_dir = r"C:\Users\kherman\Dropbox\2-AI-Greentech\citation_results"

    # Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Starting patent citation analysis...")
    print(f"Data path: {data_path}")
    print(f"Output directory: {output_dir}")

    start_time = time.time()

    # Initialize analyzer
    analyzer = LargeScalePatentCitationAnalyzer(
        data_path=data_path,
        output_dir=output_dir,
        batch_size=50  # Smaller batch size for better progress tracking
    )

    # Load data
    analyzer.load_data()

    # Run citation analysis on entire dataset
    results_df = analyzer.analyze_entire_dataset(
        max_workers=5,  # Reduced number of workers to avoid rate limiting
        resume=True
    )

    # Generate summary statistics
    analyzer.generate_summary_statistics(results_df)

    # Report execution time
    execution_time = time.time() - start_time
    hours, remainder = divmod(execution_time, 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"Citation analysis complete!")
    print(f"Execution time: {int(hours)}h {int(minutes)}m {seconds:.2f}s")
    print(f"Results saved to: {output_dir}")