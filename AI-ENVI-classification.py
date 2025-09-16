import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
import logging
from torch import nn
from torch.utils.data import Dataset, DataLoader

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PatentDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.embeddings = embeddings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'embedding': torch.tensor(self.embeddings[idx], dtype=torch.float32),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }


class PatentClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_rate=0.3):
        super(PatentClassifier, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x):
        return self.classifier(x)


def load_data(file_path):
    """Load and prepare the patent dataset"""
    logger.info(f"Loading dataset from {file_path}")
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Dataset loaded successfully with {len(df)} records")

        # Display dataset info
        logger.info(f"Columns: {df.columns.tolist()}")
        logger.info(f"Sample data:\n{df.head(2)}")

        # Check the classification column
        target_column = 'subcategory'
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")

        # Check for already classified patents
        classified_df = df[~df[target_column].isna()]
        unclassified_df = df[df[target_column].isna()]

        logger.info(f"Found {len(classified_df)} classified patents and {len(unclassified_df)} unclassified patents")

        return df, classified_df, unclassified_df, target_column

    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise


def preprocess_text(df):
    """Preprocess the patent text data"""
    # Combine relevant text fields - adjust as needed based on your data
    logger.info("Preprocessing patent text data")

    # Create a copy to avoid the SettingWithCopyWarning
    df = df.copy()

    # Fill NaN values in text columns
    df['abstract'] = df['abstract'].fillna('')

    # Convert IPC classes to strings before concatenation
    df['ipc_class_str'] = df['ipc_class'].astype(str).replace('nan', '')
    df['subclass_str'] = df['subclass'].astype(str).replace('nan', '')

    # Combine IPC information with abstract for better classification
    df['ipc_info'] = df['ipc_class_str'] + ' ' + df['subclass_str']

    # Create processed text field (combine relevant fields)
    df['processed_text'] = df['abstract'] + ' ' + df['ipc_info']

    return df


def encode_labels(classified_df, target_column):
    """Encode the target labels"""
    logger.info("Encoding target labels")
    label_encoder = LabelEncoder()
    classified_df['encoded_label'] = label_encoder.fit_transform(classified_df[target_column])

    # Log label mapping
    label_mapping = {i: label for i, label in enumerate(label_encoder.classes_)}
    logger.info(f"Label mapping: {label_mapping}")

    return classified_df, label_encoder


def generate_embeddings(texts, model_name="all-MiniLM-L6-v2"):
    """Generate embeddings using SentenceTransformer model"""
    logger.info(f"Generating embeddings using {model_name}")

    try:
        # Load model
        model = SentenceTransformer(model_name)

        # Use batched encoding for better performance
        embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)

        logger.info(f"Generated embeddings with shape: {embeddings.shape}")
        return embeddings

    except Exception as e:
        logger.error(f"Error generating embeddings: {str(e)}")
        # Fallback to another model if the specified one fails
        logger.info("Falling back to paraphrase-MiniLM-L3-v2 model (smaller and faster)")
        model = SentenceTransformer('paraphrase-MiniLM-L3-v2')
        embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
        return embeddings


def train_model(train_dataset, val_dataset, input_dim, num_classes, batch_size=32, epochs=60, learning_rate=0.03):
    """Train the patent classifier"""
    logger.info("Training patent classifier model")

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    model = PatentClassifier(input_dim=input_dim, hidden_dim=128, output_dim=num_classes)
    model.to(device)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    train_losses = []
    val_losses = []
    val_accuracies = []

    best_val_acc = 0

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} - Training"):
            embeddings = batch['embedding'].to(device)
            labels = batch['label'].to(device)

            # Forward pass
            outputs = model(embeddings)
            loss = criterion(outputs, labels)

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        # Validation
        model.eval()
        val_loss = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} - Validation"):
                embeddings = batch['embedding'].to(device)
                labels = batch['label'].to(device)

                outputs = model(embeddings)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        val_acc = accuracy_score(all_labels, all_preds)
        val_accuracies.append(val_acc)

        logger.info(
            f"Epoch {epoch + 1}/{epochs}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_patent_classifier.pth")
            logger.info(f"Saved best model with validation accuracy: {val_acc:.4f}")

    # Load best model
    model.load_state_dict(torch.load("best_patent_classifier.pth"))

    # Plot training curves
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_curves.png')

    return model, device


def predict_unclassified(model, unclassified_embeddings, label_encoder, device):
    """Predict classes for unclassified patents"""
    logger.info(f"Predicting classes for {len(unclassified_embeddings)} unclassified patents")

    model.eval()
    predictions = []

    # Process in batches to avoid memory issues
    batch_size = 64
    num_samples = len(unclassified_embeddings)

    for i in range(0, num_samples, batch_size):
        batch_end = min(i + batch_size, num_samples)
        batch = unclassified_embeddings[i:batch_end]

        with torch.no_grad():
            batch_tensor = torch.tensor(batch, dtype=torch.float32).to(device)
            outputs = model(batch_tensor)
            _, predicted = torch.max(outputs.data, 1)
            predictions.extend(predicted.cpu().numpy())

    # Convert numeric predictions to original class labels
    predicted_labels = label_encoder.inverse_transform(predictions)

    return predicted_labels


def save_results(df, unclassified_df, predicted_labels, target_column, output_file):
    """Save the classification results"""
    logger.info(f"Saving results to {output_file}")

    # Create a copy of the original dataframe
    result_df = df.copy()

    # Update the unclassified records with predictions
    for i, idx in enumerate(unclassified_df.index):
        result_df.loc[idx, target_column] = predicted_labels[i]

    # Save to CSV
    result_df.to_csv(output_file, index=False)
    logger.info(f"Results saved successfully to {output_file}")

    return result_df


def main():
    # Updated file paths
    input_file = r"C:\Users\kherman\Dropbox\2-AI-Greentech\Classification_FINAL\DATASET_manual_fv6_sorted.csv"
    output_file = r"C:\Users\kherman\Dropbox\2-AI-Greentech\Classification_FINAL\output302.csv"

    # 1. Load data
    df, classified_df, unclassified_df, target_column = load_data(input_file)

    # Reduce dataset size for faster processing
    max_classified = 600
    max_unclassified = 9000

    if len(classified_df) > max_classified:
        logger.info(
            f"Sampling {max_classified} patents from {len(classified_df)} total classified patents for faster processing")
        classified_df = classified_df.sample(max_classified, random_state=42)

    if len(unclassified_df) > max_unclassified:
        logger.info(
            f"Sampling {max_unclassified} patents from {len(unclassified_df)} total unclassified patents for faster processing")
        unclassified_df = unclassified_df.sample(max_unclassified, random_state=42)

    # 2. Preprocess text
    classified_df = preprocess_text(classified_df)
    unclassified_df = preprocess_text(unclassified_df)

    # 3. Encode labels
    classified_df, label_encoder = encode_labels(classified_df, target_column)

    # 4. Generate embeddings with faster model and batching
    logger.info("Generating embeddings for classified patents")
    classified_embeddings = generate_embeddings(classified_df['processed_text'].tolist())

    logger.info("Generating embeddings for unclassified patents")
    unclassified_embeddings = generate_embeddings(unclassified_df['processed_text'].tolist())

    # 5. Handle classes with too few examples
    label_counts = classified_df[target_column].value_counts()
    min_examples_per_class = 2
    rare_classes = label_counts[label_counts < min_examples_per_class].index.tolist()

    if rare_classes:
        logger.warning(
            f"Found {len(rare_classes)} classes with less than {min_examples_per_class} examples: {rare_classes}")
        logger.warning("These classes will be combined into an 'Other' category for training")

        # Create a copy of the classified data
        classified_df_modified = classified_df.copy()

        # Replace rare classes with "Other"
        classified_df_modified.loc[classified_df_modified[target_column].isin(rare_classes), target_column] = "Other"

        # Re-encode labels
        classified_df_modified, label_encoder = encode_labels(classified_df_modified, target_column)

        logger.info(f"After combining rare classes, we have {len(label_encoder.classes_)} classes")
    else:
        classified_df_modified = classified_df

    # 6. Split data
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            classified_embeddings,
            classified_df_modified['encoded_label'].values,
            test_size=0.2,
            random_state=42,
            stratify=classified_df_modified['encoded_label'].values
        )
    except ValueError as e:
        logger.error(f"Error in train_test_split: {str(e)}")
        logger.info("Falling back to non-stratified split")
        X_train, X_test, y_train, y_test = train_test_split(
            classified_embeddings,
            classified_df_modified['encoded_label'].values,
            test_size=0.2,
            random_state=42
        )

    # 7. Create datasets
    train_dataset = PatentDataset(X_train, y_train)
    test_dataset = PatentDataset(X_test, y_test)

    # 8. Train model with reduced epochs and larger batch size
    input_dim = classified_embeddings.shape[1]  # Embedding dimension
    num_classes = len(label_encoder.classes_)
    model, device = train_model(
        train_dataset,
        test_dataset,
        input_dim,
        num_classes,
        batch_size=16,  # Increased batch size
        epochs=60,  # Reduced epochs
        learning_rate=0.03
    )

    # 9. Predict unclassified patents
    predicted_labels = predict_unclassified(model, unclassified_embeddings, label_encoder, device)

    # 10. Save results
    result_df = save_results(df, unclassified_df, predicted_labels, target_column, output_file)

    # 11. Print summary
    logger.info("\n===== Classification Summary =====")
    logger.info(f"Total patents: {len(df)}")
    logger.info(f"Previously classified patents: {len(classified_df)}")
    logger.info(f"Newly classified patents: {len(unclassified_df)}")
    logger.info(f"Results saved to: {output_file}")

    logger.info("Classification process completed successfully!")


if __name__ == "__main__":
    main()