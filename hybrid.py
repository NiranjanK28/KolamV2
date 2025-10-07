import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet
from transformers import ViTModel, ViTConfig
from tqdm import tqdm

# Import your prepared dataloaders from dataset.py
from dataset import train_loader, val_loader, dataset  # adjust import if needed

class HybridEfficientNetViT(nn.Module):
    def __init__(self, num_classes, vit_model_name='google/vit-base-patch16-224'):
        super().__init__()
        self.efficientnet = EfficientNet.from_pretrained('efficientnet-b0')
        self.efficientnet._fc = nn.Identity()
        self.vit_config = ViTConfig.from_pretrained(vit_model_name)
        self.vit = ViTModel(self.vit_config)
        self.embedding_dim = self.vit_config.hidden_size
        self.proj = nn.Linear(1280, self.embedding_dim)
        self.pos_embed = None
        self.classifier = nn.Linear(self.embedding_dim, num_classes)

    def forward(self, x):
        B = x.size(0)
        feat_map = self.efficientnet.extract_features(x)  # [B, 1280, H, W]
        _, C, H, W = feat_map.shape
        tokens = feat_map.view(B, C, H * W).permute(0, 2, 1)
        tokens = self.proj(tokens)
        if self.pos_embed is None or self.pos_embed.size(1) != tokens.size(1):
            self.pos_embed = nn.Parameter(torch.zeros(1, tokens.size(1), self.embedding_dim, device=x.device))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        tokens = tokens + self.pos_embed
        vit_outputs = self.vit.encoder(tokens)
        pooled_output = vit_outputs.last_hidden_state.mean(dim=1)
        logits = self.classifier(pooled_output)
        return logits


def train_model(model, train_loader, val_loader, dataset, num_epochs=10, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        # Training
        model.train()
        running_loss = 0
        correct = 0
        total = 0

        train_loop = tqdm(train_loader, desc="Training")
        for inputs, labels in train_loop:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            train_loop.set_postfix(loss=running_loss/total, accuracy=correct/total)

        train_loss = running_loss / total
        train_acc = correct / total

        # Validation
        model.eval()
        running_val_loss = 0
        val_correct = 0
        val_total = 0
        all_true_labels = []
        all_pred_labels = []

        val_loop = tqdm(val_loader, desc="Validation")
        with torch.no_grad():
            for inputs, labels in val_loop:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                running_val_loss += loss.item() * labels.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

                all_true_labels.extend(labels.cpu().numpy())
                all_pred_labels.extend(preds.cpu().numpy())

                val_loop.set_postfix(loss=running_val_loss/val_total, accuracy=val_correct/val_total)

        val_loss = running_val_loss / val_total
        val_acc = val_correct / val_total

        print(f"Train Loss: {train_loss:.4f} | Train Accuracy: {train_acc:.4f}")
        print(f"Validation Loss: {val_loss:.4f} | Validation Accuracy: {val_acc:.4f}")

    # Print classification results for validation set after training
    print("\nValidation Classification Results:")
    class_names = dataset.classes
    for true_lbl, pred_lbl in zip(all_true_labels, all_pred_labels):
        print(f"True: {class_names[true_lbl]} - Predicted: {class_names[pred_lbl]}")

# Usage example, assuming you import the model and dataloaders correctly
if __name__ == "__main__":
    num_classes = len(dataset.classes)
    model = HybridEfficientNetViT(num_classes)
    train_model(model, train_loader, val_loader, dataset, num_epochs=10, lr=1e-4)
