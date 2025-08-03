import torch
import torch.nn as nn
import torch.nn.functional as F

# Sample model with different dropout rates
class DropoutNet(nn.Module):
    def __init__(self):
        super(DropoutNet, self).__init__()
        self.fc1 = nn.Linear(100, 512)
        self.dropout1 = nn.Dropout(p=0.2)
        
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(p=0.3)
        
        self.fc3 = nn.Linear(256, 128)
        self.dropout3 = nn.Dropout(p=0.4)
        
        self.output = nn.Linear(128, 10)  # For example: 10-class classification

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        
        x = F.relu(self.fc3(x))
        x = self.dropout3(x)
        
        x = self.output(x)
        return x
