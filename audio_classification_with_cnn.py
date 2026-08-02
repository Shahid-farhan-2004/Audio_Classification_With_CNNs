import torch
import torch.nn as nn
from torchaudio.datasets import SPEECHCOMMANDS
from torch.utils.data import DataLoader
from torchaudio.transforms import MelSpectrogram,AmplitudeToDB

transform=nn.Sequential(
  MelSpectrogram(sample_rate=16000,n_mels=64),
  AmplitudeToDB()
)

FIXED_LENGTH=16000

def pad_or_trim(waveform,length=FIXED_LENGTH):
  n=waveform.shape[-1]
  if n<length:
    waveform=torch.nn.functional.pad(waveform,(0,length-n))
  else:
    waveform=waveform[:,:length]
  return waveform

dataset=SPEECHCOMMANDS(root="./data",download=True,subset="validation")

label_names=sorted(set(dat[2] for dat in dataset))
label_to_idx={label:i for i,label in enumerate(label_names)}

def collate_fn(batch):
  waves,labels=[],[]
  for waveform,_,label,*_ in batch:
    waveform=pad_or_trim(waveform)
    mel=transform(waveform).squeeze(0)
    waves.append(mel)
    labels.append(label_to_idx[label])
  return torch.stack(waves),torch.tensor(labels)

loader=DataLoader(dataset,batch_size=8,shuffle=True,collate_fn=collate_fn)

class AudioCNN(nn.Module):
  def __init__(self,num_classes):
    super().__init__()
    self.conv=nn.Sequential(
      nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
      nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2)
    )
    self.fc=nn.Sequential(
      nn.Flatten(),
      nn.LazyLinear(128),
      nn.ReLU(),
      nn.Linear(128,num_classes)
    )
  def forward(self,x):
    x=x.unsqueeze(1)
    x=self.conv(x)
    x=self.fc(x)
    return x

model=AudioCNN(num_classes=len(label_names))

with torch.no_grad():
  output,_=next(iter(loader))
  model(output)

criterion=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)

for epoch in range(5):
  for x,y in loader:
    outputs=model(x)
    loss=criterion(outputs,y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
  print(f"loss is {loss.item():.4f} in epoch of {epoch+1}")




    
