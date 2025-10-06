# train_policy_reinforcement.py
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from policy_model import PolicyNetwork
from curiosity_model import Encoder
import pandas as pd
import numpy as np
from PIL import Image
from torchvision import transforms
import os

# ======================
# Dataset 定义
# ======================
class PolicyDataset(Dataset):
    def __init__(self, csv_path, img_dir, normalize_reward=True):
        self.img_dir = img_dir
        self.df = pd.read_csv(csv_path)

        # ✅ 保留有效数据
        self.df = self.df[
            (self.df['actionId'] != -1) &
            (self.df['s_t_img'].notnull()) &
            (self.df['reward'].notnull())
        ].reset_index(drop=True)

        # ✅ 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])

        # ✅ 标准化 reward
        self.normalize_reward = normalize_reward
        if self.normalize_reward:
            self.raw_rewards = self.df['reward'].values.astype(np.float32)
            self.mean = np.mean(self.raw_rewards)
            self.std = np.std(self.raw_rewards)

            if self.std < 1e-8:
                self.std = 1.0

            self.df['normalized_reward'] = (self.df['reward'] - self.mean) / self.std

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        try:
            img_path = os.path.join(self.img_dir, row['s_t_img'])
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        except Exception as e:
            print(f"⚠️ Failed to load image {img_path}: {e}")
            return self.__getitem__((idx + 1) % len(self.df))

        try:
            action = int(row['actionId'])
            reward = float(row['reward'])
            if self.normalize_reward:
                reward = (reward - self.mean) / self.std
        except Exception as e:
            print(f"⚠️ Invalid label in row {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self.df))

        return image, action, reward


# ======================
# Init
# ======================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Encoder（冻结参数，只提取 state）
encoder = Encoder().to(device)
encoder.load_state_dict(torch.load('curiosity_model_best.pth', map_location=device)['encoder'])
encoder.eval()

# Policy
policy = PolicyNetwork().to(device)

# ✅ 如果有已经训练过的 policy，就加载继续训练
if os.path.exists('policy_model.pth'):
    print("🔄 Loading existing policy_model.pth ...")
    policy.load_state_dict(torch.load('policy_model.pth', map_location=device))
else:
    print("⚠️ No existing policy_model.pth found, training from scratch.")

optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)

# ======================
# Data
# ======================
dataset = PolicyDataset('record.csv', 'screenshots')
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# ======================
# Train (继续训练)
# ======================
for epoch in range(10):
    total_loss = 0
    for imgs, actions, rewards in loader:
        imgs, actions, rewards = imgs.to(device), actions.to(device), rewards.to(device)

        with torch.no_grad():
            state = encoder(imgs)

        logits = policy(state)
        log_probs = F.log_softmax(logits, dim=1)
        selected_log_probs = log_probs[range(len(actions)), actions]

        # ✅ 加熵正则，防止过拟合
        entropy = -(log_probs * torch.exp(log_probs)).sum(dim=1).mean()

        # ✅ REINFORCE 损失
        loss = -(selected_log_probs * rewards).mean() - 0.01 * entropy

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1} Policy Loss: {total_loss / len(loader):.4f}")

# ======================
# Save 最新 policy
# ======================
torch.save(policy.state_dict(), 'policy_model.pth')
print("✅ Policy model updated and saved.")
