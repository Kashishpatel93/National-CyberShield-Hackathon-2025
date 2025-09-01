"""
Money Laundering Detection with One-Class GAN (OC-GAN)
------------------------------------------------------
- Trains GAN on normal (non-suspicious) transactions.
- Generator learns to reconstruct normal patterns.
- Discriminator + reconstruction error used to detect anomalies.

Requirements:
    pip install torch pandas scikit-learn matplotlib
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
import matplotlib.pyplot as plt

# ======================
# 1. Load dataset
# ======================
df = pd.read_csv("transactions.csv")

# Example features (edit for your schema)
features = ["amount", "hours_since_last", "country_risk"]
X = df[features].fillna(0.0).values.astype(np.float32)
y = df["is_suspicious"].values if "is_suspicious" in df.columns else None

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Use only normal samples for training
X_train = X_scaled[y == 0] if y is not None else X_scaled
X_train = torch.tensor(X_train, dtype=torch.float32)

# ======================
# 2. Define GAN
# ======================
latent_dim = 16
input_dim = X_train.shape[1]
hidden_dim = 32

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )
    def forward(self, z):
        return self.model(z)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.model(x)

G = Generator()
D = Discriminator()

criterion = nn.BCELoss()
optim_G = optim.Adam(G.parameters(), lr=1e-3)
optim_D = optim.Adam(D.parameters(), lr=1e-3)

# ======================
# 3. Train GAN
# ======================
epochs = 50
batch_size = 64
for epoch in range(epochs):
    perm = torch.randperm(X_train.size(0))
    for i in range(0, X_train.size(0), batch_size):
        real = X_train[perm[i:i+batch_size]]
        bs = real.size(0)

        # Train Discriminator
        z = torch.randn(bs, latent_dim)
        fake = G(z).detach()
        loss_D = criterion(D(real), torch.ones(bs,1)) + criterion(D(fake), torch.zeros(bs,1))
        optim_D.zero_grad()
        loss_D.backward()
        optim_D.step()

        # Train Generator
        z = torch.randn(bs, latent_dim)
        fake = G(z)
        loss_G = criterion(D(fake), torch.ones(bs,1))
        optim_G.zero_grad()
        loss_G.backward()
        optim_G.step()

    print(f"Epoch {epoch+1}/{epochs} | D Loss: {loss_D.item():.4f} | G Loss: {loss_G.item():.4f}")

# ======================
# 4. Anomaly scoring
# ======================
X_all = torch.tensor(X_scaled, dtype=torch.float32)
z = torch.randn(X_all.size(0), latent_dim)
recon = G(z)

# Score = reconstruction error + discriminator score
recon_error = torch.mean((X_all - recon)**2, dim=1).detach().numpy()
disc_score = (1 - D(X_all).detach().numpy().flatten())  # higher if looks fake
anomaly_score = recon_error + disc_score

df["anomaly_score"] = anomaly_score
if y is not None:
    auc = roc_auc_score(y, anomaly_score)
    print("ROC-AUC:", auc)
    print(classification_report(y, (anomaly_score > np.percentile(anomaly_score, 95)).astype(int)))

df.to_csv("ocgan_results.csv", index=False)
print("Saved results to ocgan_results.csv")

# ======================
# 5. Plot anomaly scores
# ======================
plt.figure(figsize=(10,4))
plt.plot(anomaly_score, label="Anomaly Score")
if y is not None:
    plt.scatter(np.where(y==1), anomaly_score[y==1], marker="x", color="red", label="True suspicious")
plt.legend()
plt.title("Money Laundering Detection with One-Class GAN")
plt.show()
