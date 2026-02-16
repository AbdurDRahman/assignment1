import cv2
import numpy as np 
import pandas as pd
import plotly.express as px
import pandas as pd
import plotly.express as px

def plot_intensity_counts(counts_array, title="Pixel Intensity Distribution"):
    """
    Plots a 256-element count array.
    x-axis: Pixel Intensity (0-255)
    y-axis: Frequency (Count)
    """
    df = pd.DataFrame({
        "Intensity": list(range(256)),
        "Count": counts_array
    })
    
    fig = px.bar(
        df, 
        x="Intensity", 
        y="Count", 
        title=title,
        labels={'Intensity': 'Pixel Intensity (V set candidates)', 'Count': 'Frequency'}
    )
    
    # Ensuring the X-axis covers the full range of pixel values
    fig.update_layout(xaxis=dict(range=[0, 255]))
    
    fig.show()
    
    # Improve layout for 256 discrete levels
    fig.update_traces(marker_line_width=0) 
    fig.update_layout(yaxis=dict(range=[0, 255], autorange="reversed"))
    
    fig.show()

image = cv2.imread('./Drishti-GS/Training/Training/Images/NORMAL/drishtiGS_008.png' , cv2.IMREAD_GRAYSCALE)

data = np.zeros(256 , int) 
x , y = np.size(image, 0) , np.size(image,1)

for i in range(0,x):
    for j in range(0,y):
        data[image[i][j]] += 1 
print(np.max(data) , np.min(data))
plot_intensity_counts(data, title="Intensity values")
