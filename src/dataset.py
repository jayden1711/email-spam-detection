import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class SpamDataset(Dataset):
    """Dataset class for spam detection."""
    
    def __init__(self, texts, labels, vocab, max_len=100):
        """
        Args:
            texts: List of text samples
            labels: List of labels (0 for ham, 1 for spam)
            vocab: Dictionary mapping words to indices
            max_len: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize and convert to indices
        tokens = self.preprocess_text(text)
        indices = [self.vocab.get(token, self.vocab['<UNK>']) for token in tokens]
        
        # Pad or truncate to max_len
        if len(indices) < self.max_len:
            indices = indices + [self.vocab['<PAD>']] * (self.max_len - len(indices))
        else:
            indices = indices[:self.max_len]
        
        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.float)
    
    @staticmethod
    def preprocess_text(text):
        """Clean and tokenize text."""
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords
        stop_words = set(stopwords.words('english'))
        tokens = [token for token in tokens if token not in stop_words]
        
        return tokens


def build_vocab(texts, min_freq=2):
    """Build vocabulary from texts."""
    word_freq = {}
    
    for text in texts:
        tokens = SpamDataset.preprocess_text(text)
        for token in tokens:
            word_freq[token] = word_freq.get(token, 0) + 1
    
    # Create vocabulary with special tokens
    vocab = {'<PAD>': 0, '<UNK>': 1}
    idx = 2
    
    for word, freq in word_freq.items():
        if freq >= min_freq:
            vocab[word] = idx
            idx += 1
    
    return vocab


def load_data(file_path, test_size=0.2, random_state=42):
    """Load and split data into train and test sets."""
    # Read CSV
    df = pd.read_csv(file_path, encoding='latin-1')
    
    # Assuming columns are named 'v1' (label) and 'v2' (text) or similar
    # Adjust column names based on your dataset
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df[['v1', 'v2']]
        df.columns = ['label', 'text']
    else:
        # Assume first column is label, second is text
        df = df.iloc[:, :2]
        df.columns = ['label', 'text']
    
    # Convert labels to binary
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'].values,
        df['label'].values,
        test_size=test_size,
        random_state=random_state,
        stratify=df['label'].values
    )
    
    return X_train, X_test, y_train, y_test


def create_data_loaders(X_train, X_test, y_train, y_test, vocab, batch_size=32, max_len=100):
    """Create PyTorch data loaders."""
    train_dataset = SpamDataset(X_train, y_train, vocab, max_len)
    test_dataset = SpamDataset(X_test, y_test, vocab, max_len)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )
    
    return train_loader, test_loader