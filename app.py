import streamlit as st
import torch

from deeplearn import steeldefect

model = steeldefect(num_classes = 6)
model.load_state_dict(torch.load('deeplearn.pth', map_location='cpu'))
model.eval()
st.set_page_config(page_title='NEU-DET image classifier', page_icon='')
st.title('NEU-DET steel defect classifier')
st.write('Upload a steel sheet image to scan the defect')

Upload = st.file_uploader('Upload image:', type = ['jpeg', 'png', 'bmp', 'jpg'])

if st.button('Scan'):
    prediction = model.predict(Upload)
    if prediction == {
        0:'crazing',
        1:'inclusion',
        2:'patches',
        3:'pitted_surface',
        4:'rolled_in scale',
        5:'scratches'
    }: 
        st.success(f'Your steel has {prediction}')
    else:
        st.warning('Please upload steel sheet image')