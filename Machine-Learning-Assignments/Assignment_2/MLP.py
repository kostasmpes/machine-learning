# %% [In 1]
import torch
import torch.nn as nn 
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt 
import numpy as np
from collections import Counter
import torch.utils.data as data
from torchvision import datasets

# %% [In 2]
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# %% [In 3]
# Hyper-parameters
input_size = 784 # 28x28
hidden_size = 100 
num_classes = 10
num_epochs = 15
batch_size = 100
learning_rate = 0.001

# %% [In 4]
# Import MNIST dataset 
train_dataset = torchvision.datasets.MNIST(root='./data', 
                                          train=True, 
                                    transform=transforms.ToTensor(),  
                                         download=True)
test_dataset = torchvision.datasets.MNIST(root='./data', 
                                         train=False, 
                                         transform=transforms.ToTensor()) 

# %% [In 5]
# Data loader
train_loader = torch.utils.data.DataLoader(dataset=train_dataset, 
                                          batch_size=batch_size, 
                                          shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset, 
                                         batch_size=batch_size, 
                                         shuffle=False) 

# %% [In 6]
# Show example images
examples = iter(test_loader)
example_data, example_targets = next(examples)
for i in range(6):
    plt.subplot(2,3,i+1)
    plt.imshow(example_data[i][0], cmap='gray')
plt.show() 

# %% [In 7]
# Define the neural network model
class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self).__init__()
        self.input_size = input_size
        self.l1 = nn.Linear(input_size, hidden_size) 
        self.relu = nn.ReLU()
        self.l2 = nn.Linear(hidden_size, num_classes)   
 
    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)
        out = self.l2(out)
        out = F.log_softmax(out, dim=1)
        return out 

# %% [In 8]
# Initialize the model
model = NeuralNet(input_size, hidden_size, num_classes).to(device)

# %% [In 9]
# Loss and optimizer
criterion = nn.NLLLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) 

# %% [In 10]
# Train the model
n_total_steps = len(train_loader)
for epoch in range(num_epochs):
    model.train()
    for i, (images, labels) in enumerate(train_loader):  
        # original shape: [100, 1, 28, 28]
        # resized: [100, 784]
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step() 
        if (i+1) % 100 == 0:
             print (f'Epoch [{epoch+1}/{num_epochs}], Step[{i+1}/{n_total_steps}], Loss: {loss.item():.4f}') 

# %% [In 11]
# Apply the trained model to test data
model.eval()
with torch.no_grad():
    n_correct = 0
    n_samples = 0
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        outputs = model(images)
        # max returns (value ,index)
        _, predicted = torch.max(outputs.data, 1)
        n_samples += labels.size(0)
        n_correct += (predicted == labels).sum().item() 
    acc = 100.0 * n_correct / n_samples
    print(f'Accuracy of the network on the 10000 test images: {acc} %') 

# %% [In 12]
# Print Labels for Test Set
model.eval()
with torch.no_grad():
    list1=[]
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        outputs = model(images)
        # max returns (value ,index)
        _, predicted = torch.max(outputs.data, 1)
        com = torch.eq(labels,predicted)
        #print(com)
        res = [i for i, val in enumerate(com) if not val]
        #print(res)
        for i in res:
            print(labels[i].item()) 
            list1.append(labels[i].item())
    print("PlithOs Psifiwn pou apotinxganei to MLP",Counter(list1))
            
    

# %%
 

# %% [In 13]
# Print Images for Test Set
model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        outputs = model(images)
        # max returns (value ,index)
        _, predicted = torch.max(outputs.data, 1)
        com = torch.eq(labels,predicted)
        #print(com)
        res = [i for i, val in enumerate(com) if not val]
        #print(res)
        for i in res:
            #print(images[i])
            plt.imshow(images[i].reshape(28,28),cmap='gray')
            plt.show()
    

# %% [In 14]
for i in range(8):
    plt.subplot(2,4,i+1)
    plt.imshow(images[i].reshape(28,28), cmap='gray')
plt.show()

# %% [In 15]
print('Train data set :',len(train_dataset))
print('Train data set :',len(test_dataset))

# %% [In 16]
# Split of traind data in (90% train , 10% valid) , 10% test set fixed
train_set_size = int(len(train_dataset) * 0.9)
valid_set_size = len(train_dataset) - train_set_size
train_dataset, valid_dataset = data.random_split(train_dataset, [train_set_size, valid_set_size])

# %% [In 17]
print('Train data set:', len(train_dataset))
print('Test data set:', len(test_dataset))
print('Valid data set:', len(valid_dataset))

# %% [In 18]
# Data loader
train_loader = torch.utils.data.DataLoader(dataset=train_dataset, 
                                          batch_size=batch_size, 
                                          shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset, 
                                         batch_size=batch_size, 
                                         shuffle=False) 
valid_loader = torch.utils.data.DataLoader(dataset=valid_dataset,
                                           batch_size=batch_size,
                                            shuffle=False)

# %% [In 19]
# Erotima 3
list_valid=[]
list_valid1=[]
def validAccuracy (model,valid_dataset):
    model.eval()
    accuracy = 0.0
    n_samples = 0.0
    
    with torch.no_grad():
        for images,labels in valid_loader:
            images = images.reshape(-1, 28*28).to(device)
            labels = labels.to(device)
            # run the model on the valid set to predict labels
            outputs = model(images)
            # the label with the highest energy will be our prediction
            _, predicted = torch.max(outputs.data, 1)
            n_samples += labels.size(0)
            accuracy += (predicted == labels).sum().item()
    
    # compute the accuracy
    accuracy = (100 * accuracy / n_samples)
    list_valid.append(accuracy)
    list_valid1.append(accuracy)
    return(accuracy)



best_accuracy = 0.0
n_total_steps = len(train_loader)
for epoch in range(num_epochs):
    model.train()
    for i, (images, labels) in enumerate(train_loader):  
        # original shape: [100, 1, 28, 28]
        # resized: [100, 784]
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step() 
        if (i+1) % 100 == 0:
             print (f'Epoch [{epoch+1}/{num_epochs}], Step[{i+1}/{n_total_steps}], Loss: {loss.item():.4f}') 
    accuracy = validAccuracy(model,valid_dataset)
    print('For epoch', epoch+1,'the valid accuracy over the whole valid set is %.4f %%' % (accuracy))
    if (accuracy > best_accuracy):
        best_accuracy = accuracy
    else:
        break
            

# %% [In 20]
print(list_valid)

# %% [In 21]
# Apply the trained model to test data
model.eval()
with torch.no_grad():
    n_correct = 0
    n_samples = 0
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        outputs = model(images)
        # max returns (value ,index)
        _, predicted = torch.max(outputs.data, 1)
        n_samples += labels.size(0)
        n_correct += (predicted == labels).sum().item() 
    acc = 100.0 * n_correct / n_samples
    print(f'Accuracy of the network on the 10000 test images: {acc} %') 

# %% [In 22]
# Erotima 4
# Train the model
n_total_steps = len(train_loader)
learn_rate = [0.0001,0.001,0.01,0.1,1]
for lr in learn_rate:
    n_total_steps = len(train_loader)
    for epoch in range(num_epochs):
        model.train()
        for i, (images, labels) in enumerate(train_loader):  
            # original shape: [100, 1, 28, 28]
            # resized: [100, 784]
            images = images.reshape(-1, 28*28).to(device)
            labels = labels.to(device)
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step() 
            if (i+1) % 100 == 0:
                print (f'Epoch [{epoch+1}/{num_epochs}], Step[{i+1}/{n_total_steps}], Loss: {loss.item():.4f}') 
    accuracy = validAccuracy(model,valid_dataset)
    print('For Learning rate', lr,'the valid accuracy over the whole valid set is %.6f %%' % (accuracy))

# %% [In 24]
print(list_valid[4:])

# %% [In 25]
# Plot 
plt.figure(figsize=(20,10))
plt.plot(learn_rate,list_valid[4:],color='green',markersize=10,label='Valid Accuracy for each Learning rate')
plt.legend()
plt.title('Learning rate VS validation accuracy')
plt.xlabel('learning rate')
plt.ylabel('validation accuracy')

# %% [In 26]
# Best value learning rate is 0.001
# Hyper-parameters
input_size = 784 # 28x28
hidden_size = 100 
num_classes = 10
num_epochs = 5
batch_size = 100
learning_rate = 0.001
dropout = 0.1
# Define the neural network model
class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self).__init__()
        self.input_size = input_size
        self.l1 = nn.Linear(input_size, hidden_size) 
        self.relu = nn.ReLU()
        self.l2 = nn.Linear(hidden_size, num_classes)   
 
    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)
        out = self.l2(out)
        out = F.log_softmax(out, dim=1)
        return out 
# Initialize the model
model = NeuralNet(input_size, hidden_size, num_classes).to(device)
# Loss and optimizer
criterion = nn.NLLLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) 

# %% [In 27]
# Train the model for LR = 0.001
n_total_steps = len(train_loader)
for epoch in range(num_epochs):
    model.train()
    for i, (images, labels) in enumerate(train_loader):  
        # original shape: [100, 1, 28, 28]
        # resized: [100, 784]
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step() 
        if (i+1) % 100 == 0:
             print (f'Epoch [{epoch+1}/{num_epochs}], Step[{i+1}/{n_total_steps}], Loss: {loss.item():.4f}') 

# %% [In 28]
# Apply the trained model to test data for LR= 0.001
model.eval()
with torch.no_grad():
    n_correct = 0
    n_samples = 0
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        outputs = model(images)
        # max returns (value ,index)
        _, predicted = torch.max(outputs.data, 1)
        n_samples += labels.size(0)
        n_correct += (predicted == labels).sum().item() 
    acc = 100.0 * n_correct / n_samples
    print(f'Accuracy of the network on the 10000 test images: {acc} %') 

# %%
 

# %% [In 29]
print('Train data set:', len(train_dataset))
print('Test data set:', len(test_dataset))
print('Valid data set:', len(valid_dataset))

# %% [In 30]
# Erotima 5
# Train the model
n_total_steps = len(train_loader)
hidden_layer = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
for hd in hidden_layer:
    n_total_steps = len(train_loader)
    for epoch in range(num_epochs):
        model.train()
        for i, (images, labels) in enumerate(train_loader):  
            # original shape: [100, 1, 28, 28]
            # resized: [100, 784]
            images = images.reshape(-1, 28*28).to(device)
            labels = labels.to(device)
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step() 
            if (i+1) % 100 == 0:
                print (f'Epoch [{epoch+1}/{num_epochs}], Step[{i+1}/{n_total_steps}], Loss: {loss.item():.4f}') 
    accuracy = validAccuracy(model,valid_dataset)
    print('For Hidden Layer', hd,'the valid accuracy over the whole valid set is %.6f %%' % (accuracy))

# %% [In 33]
print(list_valid[9:])

# %% [In 34]
# Plot 
plt.figure(figsize=(10,6))
plt.plot(hidden_layer,list_valid[9:],color='green',markersize=10,label='Valid Accuracy for each Hidden Layer')
plt.legend()
plt.title('Hidden Layer VS validation accuracy')
plt.xlabel('Hidden Layer')
plt.ylabel('validation accuracy')

# %% [In 35]
# Best value Hidden Layer is 600
# Hyper-parameters
input_size = 784 # 28x28
hidden_size = 100 
num_classes = 10
num_epochs = 5
batch_size = 100
learning_rate = 0.001

# Define the neural network model
class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self).__init__()
        self.input_size = input_size
        self.l1 = nn.Linear(input_size, hidden_size) 
        self.relu = nn.ReLU()
        self.l2 = nn.Linear(hidden_size, num_classes)   
 
    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)
        out = self.l2(out)
        out = F.log_softmax(out, dim=1)
        return out 
# Initialize the model
model = NeuralNet(input_size, hidden_size, num_classes).to(device)
# Loss and optimizer
criterion = nn.NLLLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) 

# %% [In 36]
# Train the model for HL = 600
n_total_steps = len(train_loader)
for epoch in range(num_epochs):
    model.train()
    for i, (images, labels) in enumerate(train_loader):  
        # original shape: [100, 1, 28, 28]
        # resized: [100, 784]
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step() 
        if (i+1) % 100 == 0:
             print (f'Epoch [{epoch+1}/{num_epochs}], Step[{i+1}/{n_total_steps}], Loss: {loss.item():.4f}') 

# %% [In 37]
# Apply the trained model to test data for HL=600
model.eval()
with torch.no_grad():
    n_correct = 0
    n_samples = 0
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        outputs = model(images)
        # max returns (value ,index)
        _, predicted = torch.max(outputs.data, 1)
        n_samples += labels.size(0)
        n_correct += (predicted == labels).sum().item() 
    acc = 100.0 * n_correct / n_samples
    print(f'Accuracy of the network on the 10000 test images for hidden layer 600 is : {acc} %') 

# %% [In 39]
# Hyper-parameters
input_size = 784 # 28x28
hidden_size = 500 
num_classes = 10
num_epochs = 5
batch_size = 100
learning_rate = 0.001
dropout = 0.1
# Define the neural network model
class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, dropout):
        super(NeuralNet, self).__init__()
        self.input_size = input_size
        self.l1 = nn.Linear(input_size, hidden_size) 
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.l2 = nn.Linear(hidden_size, num_classes)  
         
 
    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)
        out = self.l2(out)
        out = self.dropout(out)
        out = F.log_softmax(out, dim=1)
        return out 
# Initialize the model
model = NeuralNet(input_size, hidden_size, num_classes,dropout).to(device)
# Loss and optimizer
criterion = nn.NLLLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) 

# %% [In 40]
print('Train data set:', len(train_dataset))
print('Test data set:', len(test_dataset))
print('Valid data set:', len(valid_dataset))

# %% [In 41]
# Erotima 6
# Train the model
n_total_steps = len(train_loader)
dropout = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
for dr in dropout:
    n_total_steps = len(train_loader)
    for epoch in range(num_epochs):
        model.train()
        for i, (images, labels) in enumerate(train_loader):  
            # original shape: [100, 1, 28, 28]
            # resized: [100, 784]
            images = images.reshape(-1, 28*28).to(device)
            labels = labels.to(device)
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step() 
            if (i+1) % 100 == 0:
                print (f'Epoch [{epoch+1}/{num_epochs}], Step[{i+1}/{n_total_steps}], Loss: {loss.item():.4f}') 
    accuracy = validAccuracy(model,valid_dataset)
    print('For each Dropout', dr,'the valid accuracy over the whole valid set is %.6f %%' % (accuracy))

# %% [In 42]
print(list_valid[19:])

# %% [In 43]
# Plot 
plt.figure(figsize=(10,6))
plt.plot(dropout,list_valid[19:],color='green',markersize=10,label='Valid Accuracy for each Hidden Layer')
plt.legend()
plt.title('Dropout VS validation accuracy')
plt.xlabel('Dropout')
plt.ylabel('validation accuracy')

# %% [In 44]
# Hyper-parameters
input_size = 784 # 28x28
hidden_size = 500 
num_classes = 10
num_epochs = 5
batch_size = 100
learning_rate = 0.001
dropout = 0.5
# Define the neural network model
class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, dropout):
        super(NeuralNet, self).__init__()
        self.input_size = input_size
        self.l1 = nn.Linear(input_size, hidden_size) 
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.l2 = nn.Linear(hidden_size, num_classes)  
         
 
    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)
        out = self.l2(out)
        out = self.dropout(out)
        out = F.log_softmax(out, dim=1)
        return out 
# Initialize the model
model = NeuralNet(input_size, hidden_size, num_classes,dropout).to(device)
# Loss and optimizer
criterion = nn.NLLLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) 

# %% [In 45]
# Train the model for dropout = 0.5
n_total_steps = len(train_loader)
for epoch in range(num_epochs):
    model.train()
    for i, (images, labels) in enumerate(train_loader):  
        # original shape: [100, 1, 28, 28]
        # resized: [100, 784]
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step() 
        if (i+1) % 100 == 0:
             print (f'Epoch [{epoch+1}/{num_epochs}], Step[{i+1}/{n_total_steps}], Loss: {loss.item():.4f}') 

# %% [In 46]
#dropout = 0.5
# Apply the trained model to test data
model.eval()
with torch.no_grad():
    n_correct = 0
    n_samples = 0
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        outputs = model(images)
        # max returns (value ,index)
        _, predicted = torch.max(outputs.data, 1)
        n_samples += labels.size(0)
        n_correct += (predicted == labels).sum().item() 
    acc = 100.0 * n_correct / n_samples
    print(f'Accuracy of the network on the 10000 test images for dropout 0.5 is : {acc} %')

# %% [In 48]
#erwtima 7
# Hyper-parameters
input_size = 784 # 28x28
hidden_size = 100 
num_classes = 10
num_epochs = 5
batch_size = 100
learning_rate = 0.001
# Define the neural network model
class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self).__init__()
        self.input_size = input_size
        self.l1 = nn.Linear(input_size, hidden_size) 
        self.Tanh = nn.Tanh()
        self.l2 = nn.Linear(hidden_size, num_classes)   
 
    def forward(self, x):
        out = self.l1(x)
        out = self.Tanh(out)
        out = self.l2(out)
        out = F.log_softmax(out, dim=1)
        return out 
# Initialize the model
model = NeuralNet(input_size, hidden_size, num_classes).to(device)
# Loss and optimizer
criterion = nn.NLLLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) 

# %% [In 49]
# Train the model
n_total_steps = len(train_loader)
for epoch in range(num_epochs):
    model.train()
    for i, (images, labels) in enumerate(train_loader):  
        # original shape: [100, 1, 28, 28]
        # resized: [100, 784]
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step() 
        if (i+1) % 100 == 0:
             print (f'Epoch [{epoch+1}/{num_epochs}], Step[{i+1}/{n_total_steps}], Loss: {loss.item():.4f}')

# %% [In 50]
# Apply the trained model to test data
model.eval()
with torch.no_grad():
    n_correct = 0
    n_samples = 0
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        outputs = model(images)
        # max returns (value ,index)
        _, predicted = torch.max(outputs.data, 1)
        n_samples += labels.size(0)
        n_correct += (predicted == labels).sum().item() 
    acc = 100.0 * n_correct / n_samples
    print(f'Accuracy of the network on the 10000 test images: {acc} %') 

# %% [In 51]
# Print Labels for Test Set
model.eval()
with torch.no_grad():
    list1=[]
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        outputs = model(images)
        # max returns (value ,index)
        _, predicted = torch.max(outputs.data, 1)
        com = torch.eq(labels,predicted)
        #print(com)
        res = [i for i, val in enumerate(com) if not val]
        #print(res)
        for i in res:
            print(labels[i].item()) 
            list1.append(labels[i].item())
    print("PlithOs Psifiwn pou apotinxganei to MLP",Counter(list1))

# %% [In 52]
# Print Images for Test Set
model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        outputs = model(images)
        # max returns (value ,index)
        _, predicted = torch.max(outputs.data, 1)
        com = torch.eq(labels,predicted)
        #print(com)
        res = [i for i, val in enumerate(com) if not val]
        #print(res)
        for i in res:
            #print(images[i])
            plt.imshow(images[i].reshape(28,28),cmap='gray')
            plt.show()

# %% [In 58]
# Erotima 8
# Hyper-parameters
input_size = 784 # 28x28
hidden_size1 = 500
hidden_size2=200
num_classes = 10
num_epochs = 5
batch_size = 100
learning_rate = 0.001
dropout = 0.2
# Define the neural network model
class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes,dropout):
        super(NeuralNet, self).__init__()
        self.input_size = input_size
        self.l1 = nn.Linear(input_size, hidden_size1)
        self.l2 = nn.Linear(input_size, hidden_size2)
        self.relu = nn.ReLU()
        self.l3 = nn.Linear(hidden_size2, num_classes)   
 
    def forward(self, x):
        out = self.l1(x)
        out = self.l2(x)
        out = self.relu(out)
        out = self.l3(out)
        out = F.log_softmax(out, dim=1)
        return out 

# Initialize the model
model = NeuralNet(input_size, hidden_size, num_classes,dropout).to(device)
# Loss and optimizer
criterion = nn.NLLLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) 

# %% [In 59]
# Train the model
n_total_steps = len(train_loader)
for epoch in range(num_epochs):
    model.train()
    for i, (images, labels) in enumerate(train_loader):  
        # original shape: [100, 1, 28, 28]
        # resized: [100, 784]
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step() 
        if (i+1) % 100 == 0:
             print (f'Epoch [{epoch+1}/{num_epochs}], Step[{i+1}/{n_total_steps}], Loss: {loss.item():.4f}')

# %% [In 60]
# Apply the trained model to test data
model.eval()
with torch.no_grad():
    n_correct = 0
    n_samples = 0
    for images, labels in test_loader:
        images = images.reshape(-1, 28*28).to(device)
        labels = labels.to(device)
        outputs = model(images)
        # max returns (value ,index)
        _, predicted = torch.max(outputs.data, 1)
        n_samples += labels.size(0)
        n_correct += (predicted == labels).sum().item() 
    acc = 100.0 * n_correct / n_samples
    print(f'Accuracy of the network on the 10000 test images: {acc} %') 

# %%
 
