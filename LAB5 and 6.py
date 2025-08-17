# LAB 5 & 6 - Image Processing, ML, XAI, Compression + Metrics
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import data, util
from skimage.filters import sobel
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import adjusted_rand_score, silhouette_score, jaccard_score
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_digits
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# ---------------------------------------------------
# 1. Filtering (Old vs New)
# ---------------------------------------------------
print("\n--- Task 1: Filtering ---")
image = data.astronaut()
noisy_img = util.random_noise(image, mode='s&p', amount=0.2)

# Old: Median Filter
median_filtered = cv2.medianBlur((noisy_img*255).astype(np.uint8), 3)
# New: Bilateral Filter
bilateral_filtered = cv2.bilateralFilter((noisy_img*255).astype(np.uint8), 9, 75, 75)

# Metrics
psnr_median = psnr(image, median_filtered)
psnr_bilateral = psnr(image, bilateral_filtered)
ssim_median = ssim(image, median_filtered, channel_axis=2)
ssim_bilateral = ssim(image, bilateral_filtered, channel_axis=2)

print(f"Median Filter -> PSNR: {psnr_median:.2f}, SSIM: {ssim_median:.4f}")
print(f"Bilateral Filter -> PSNR: {psnr_bilateral:.2f}, SSIM: {ssim_bilateral:.4f}")

plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.imshow(noisy_img); plt.title("Noisy Image"); plt.axis("off")
plt.subplot(1,3,2); plt.imshow(median_filtered); plt.title("Median Filter (Old)"); plt.axis("off")
plt.subplot(1,3,3); plt.imshow(bilateral_filtered); plt.title("Bilateral Filter (New)"); plt.axis("off")
plt.show()

# ---------------------------------------------------
# 2. Segmentation (Old vs New)
# ---------------------------------------------------
print("\n--- Task 2: Segmentation ---")
coins = data.coins()
# Old: Thresholding
_, old_thresh = cv2.threshold(coins, 128, 255, cv2.THRESH_BINARY)
# New: Edge-based Segmentation
edges = sobel(coins)
edges_bin = (edges > 0.05).astype(np.uint8) * 255

# Metrics (using Jaccard Index)
jaccard_old = jaccard_score(coins.flatten() > 128, old_thresh.flatten() > 0)
jaccard_new = jaccard_score(coins.flatten() > 128, edges_bin.flatten() > 0)
print(f"Threshold (Old) Jaccard: {jaccard_old:.4f}")
print(f"Sobel (New) Jaccard: {jaccard_new:.4f}")

plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.imshow(coins, cmap='gray'); plt.title("Original"); plt.axis("off")
plt.subplot(1,3,2); plt.imshow(old_thresh, cmap='gray'); plt.title("Threshold (Old)"); plt.axis("off")
plt.subplot(1,3,3); plt.imshow(edges, cmap='gray'); plt.title("Sobel (New)"); plt.axis("off")
plt.show()

# ---------------------------------------------------
# 3. Classification (Old vs New)
# ---------------------------------------------------
print("\n--- Task 3: Classification ---")
digits = load_digits()
X, y = digits.data, digits.target
X_train, X_test = X[:1400], X[1400:]
y_train, y_test = y[:1400], y[1400:]

# Old: Logistic Regression
clf_old = LogisticRegression(max_iter=2000)
clf_old.fit(X_train, y_train)
y_pred_old = clf_old.predict(X_test)

acc_old = accuracy_score(y_test, y_pred_old)
prec_old = precision_score(y_test, y_pred_old, average="macro")
rec_old = recall_score(y_test, y_pred_old, average="macro")
f1_old = f1_score(y_test, y_pred_old, average="macro")

# New: CNN (PyTorch)
transform = transforms.Compose([transforms.ToTensor()])
trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 1)
        self.fc1 = nn.Linear(26*26*16, 128)
        self.fc2 = nn.Linear(128, 10)
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn = SimpleCNN().to(device)
optimizer = torch.optim.Adam(cnn.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# Train (1 epoch demo)
cnn.train()
for images, labels in trainloader:
    images, labels = images.to(device), labels.to(device)
    optimizer.zero_grad()
    output = cnn(images)
    loss = criterion(output, labels)
    loss.backward()
    optimizer.step()
    break  # demo training

# Evaluate CNN
cnn.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        outputs = cnn(images)
        _, predicted = torch.max(outputs, 1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())
        break  # demo eval

acc_new = accuracy_score(y_true, y_pred)
prec_new = precision_score(y_true, y_pred, average="macro")
rec_new = recall_score(y_true, y_pred, average="macro")
f1_new = f1_score(y_true, y_pred, average="macro")

print(f"Logistic Regression -> Acc:{acc_old:.4f}, Prec:{prec_old:.4f}, Rec:{rec_old:.4f}, F1:{f1_old:.4f}")
print(f"CNN (demo) -> Acc:{acc_new:.4f}, Prec:{prec_new:.4f}, Rec:{rec_new:.4f}, F1:{f1_new:.4f}")

# ---------------------------------------------------
# 4. Clustering (Old vs New) + Visualization
# ---------------------------------------------------
print("\n--- Task 4: Clustering ---")
X = digits.data
y_true = digits.target

# Old: KMeans
kmeans = KMeans(n_clusters=10, n_init=10, random_state=42)
clusters_old = kmeans.fit_predict(X)

# New: PCA + KMeans
pca = PCA(n_components=20, random_state=42)
X_pca = pca.fit_transform(X)
clusters_new = KMeans(n_clusters=10, n_init=10, random_state=42).fit_predict(X_pca)

# Metrics
ari_old = adjusted_rand_score(y_true, clusters_old)
ari_new = adjusted_rand_score(y_true, clusters_new)
sil_old = silhouette_score(X, clusters_old)
sil_new = silhouette_score(X_pca, clusters_new)

print(f"KMeans -> ARI:{ari_old:.4f}, Silhouette:{sil_old:.4f}")
print(f"PCA+KMeans -> ARI:{ari_new:.4f}, Silhouette:{sil_new:.4f}")

# Visualization
pca_vis = PCA(n_components=2, random_state=42)
X_vis = pca_vis.fit_transform(X)

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.scatter(X_vis[:,0], X_vis[:,1], c=clusters_old, cmap="tab10", s=10)
plt.title("Old KMeans Clusters")
plt.axis("off")

plt.subplot(1,2,2)
plt.scatter(X_vis[:,0], X_vis[:,1], c=clusters_new, cmap="tab10", s=10)
plt.title("New PCA + KMeans Clusters")
plt.axis("off")

plt.show()

# ---------------------------------------------------
# 5. XAI (Grad-CAM on CNN)
# ---------------------------------------------------
print("\n--- Task 5: XAI with Grad-CAM ---")
img, label = testset[15]
input_tensor = img.unsqueeze(0).to(device)

cam_cnn = GradCAM(model=cnn, target_layers=[cnn.conv1])
grayscale_cam = cam_cnn(input_tensor=input_tensor, targets=None)[0]

rgb_img = np.float32(img.permute(1,2,0).numpy())
visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

plt.figure(figsize=(10,5))
plt.subplot(1,2,1); plt.imshow(rgb_img, cmap='gray'); plt.title(f"Original - {label}"); plt.axis("off")
plt.subplot(1,2,2); plt.imshow(visualization); plt.title("Grad-CAM Heatmap"); plt.axis("off")
plt.show()

# ---------------------------------------------------
# 6. Compression
# ---------------------------------------------------
print("\n--- Task 6: Compression ---")
encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 30]
_, encimg = cv2.imencode('.jpg', (image*255).astype(np.uint8), encode_param)
decimg = cv2.imdecode(encimg, 1)

psnr_comp = psnr(image, decimg)
ssim_comp = ssim(image, decimg, channel_axis=2)

print(f"Original Size: {(image.nbytes/1024):.2f} KB")
print(f"Compressed Size: {(len(encimg)/1024):.2f} KB")
print(f"Compression -> PSNR:{psnr_comp:.2f}, SSIM:{ssim_comp:.4f}")

plt.figure(figsize=(12,4))
plt.subplot(1,2,1); plt.imshow(image); plt.title("Original Image"); plt.axis("off")
plt.subplot(1,2,2); plt.imshow(decimg); plt.title("Compressed Image"); plt.axis("off")
plt.show()
