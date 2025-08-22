'''
Problem Tanimi : mnist veri setini kullanarak rakam sınıflandırma problemi.
MNİST
ANN : Yapay Sinir Ağları 

'''

# %% Library 
import torch  # pytorch , tensor işlemleri
import torch.nn as nn #  yapay sinir ağı katmanlarını tanımlamak için kullanacağız 
import torch.optim as optim # optimizasyon algoritmlaranı içeren modul
import torchvision # görüntü işleme ve pre-defined modelleri içerir
import torchvision.transforms as transforms # görüntü dönüşümleri yapmak
import matplotlib.pyplot as plt # görselleştirme için kullanacağız

# Optional : cihazı belirleme kodu
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Data Loading
def get_data_loader(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    # Pytorch veri yükleyicisini oluştur
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
train_loader, test_loader = get_data_loader()


    # Pytorch veri yükleyicisini oluştur
# Visualization

# %% Define ANN Model

# Create Model and Compile

# %%  Train

# %%  Test