import torch
import argparse
from model import SpamClassifier
from dataset import SpamDataset


def predict(text, model, vocab, device, max_len=100):
    """Predict if a text is spam or not."""
    model.eval()
    
    # Preprocess text
    tokens = SpamDataset.preprocess_text(text)
    indices = [vocab.get(token, vocab['<UNK>']) for token in tokens]
    
    # Pad or truncate
    if len(indices) < max_len:
        indices = indices + [vocab['<PAD>']] * (max_len - len(indices))
    else:
        indices = indices[:max_len]
    
    # Convert to tensor
    input_tensor = torch.tensor([indices], dtype=torch.long).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(input_tensor)
        probability = output.item()
    
    return probability


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    print('Loading model...')
    checkpoint = torch.load(args.model_path, map_location=device)
    
    vocab = checkpoint['vocab']
    config = checkpoint['config']
    
    model = SpamClassifier(
        vocab_size=config['vocab_size'],
        embedding_dim=config['embedding_dim'],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        dropout=config['dropout']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print('Model loaded successfully!')
    
    # Interactive mode or single prediction
    if args.text:
        probability = predict(args.text, model, vocab, device, config['max_len'])
        label = 'SPAM' if probability > 0.5 else 'HAM'
        
        print(f'\nText: {args.text}')
        print(f'Prediction: {label}')
        print(f'Spam probability: {probability:.4f}')
    else:
        # Interactive mode
        print('\nInteractive mode. Type "quit" to exit.')
        while True:
            text = input('\nEnter text: ')
            if text.lower() == 'quit':
                break
            
            probability = predict(text, model, vocab, device, config['max_len'])
            label = 'SPAM' if probability > 0.5 else 'HAM'
            
            print(f'Prediction: {label}')
            print(f'Spam probability: {probability:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict spam')
    parser.add_argument('--model_path', type=str, default='models/spam_classifier.pth',
                        help='Path to trained model')
    parser.add_argument('--text', type=str, default=None,
                        help='Text to classify (optional, interactive mode if not provided)')
    
    args = parser.parse_args()
    main(args)