import streamlit as st
import torch.nn as nn
import torch
from torchvision import transforms
from PIL import Image

class steeldefect(nn.Module):
    def __init__(self, num_classes = 6):
        super(steeldefect, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels = 3, out_channels = 16, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2),


            nn.Conv2d(in_channels = 16, out_channels = 32, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2),


            nn.Conv2d(in_channels = 32, out_channels = 64, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*25*25, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, X):
        X = self.features(X)
        X = self.classifier(X)
        return X



model = steeldefect(num_classes=6)
model.load_state_dict(torch.load('deeplearn.pth', map_location='cpu'))
model.eval()

class_name = {
        0:'crazing',
        1:'inclusion',
        2:'patches',
        3:'pitted_surface',
        4:'rolled_in scale',
        5:'scratches'
    } 
transform = transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

st.set_page_config(page_title='NEU-DET image classifier', page_icon='')
st.title('NEU-DET steel defect classifier')
st.write('Upload a steel sheet image to scan the defect')

Upload = st.file_uploader('Upload image:', type = ['jpeg', 'png', 'bmp', 'jpg'])
if Upload is not None:
    image = Image.open(Upload)
    st.image(image, caption='Uploaded Steel Image', width=250)

    if st.button('Scan'):
        img_tensor = transform(image).unsqueeze(0)  # (1, 3, 200, 200) batch shape banane ke liye
        with torch.no_grad():
            outputs = model(img_tensor)
            _, predicted = torch.max(outputs, 1)
            defect_name = class_name[predicted.item()]
            
        st.success(f'Your steel has: **{defect_name}**')
else:
        st.warning('Please upload steel sheet image')