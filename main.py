import pandas as pd
import plotly.express as px

def plot_histogram(data_list, bins=None, title="Data Distribution"):

    df = pd.DataFrame(data_list, columns=["Value"])
    
    fig = px.histogram(
        df, 
        x="Value", 
        nbins=bins, 
        title=title,
        labels={'Value': 'Measurement Range', 'count': 'Frequency'}
    )
    
    fig.update_traces(marker_line_width=1, marker_line_color="white")
    
    fig.show()

def plot_list_by_index(data_list, title="List Data Plot"):

    df = pd.DataFrame(data_list, columns=["Value"])
    
    fig = px.line(
        df, 
        x=df.index, 
        y="Value", 
        title=title,
        labels={'index': 'List Index', 'Value': 'Input Data'}
    )
    
    fig.update_traces(mode='lines+markers')
    
    fig.show()

# Example Usage:
if __name__ == "__main__":
    # Sample data: scores from 0 to 100
    scores = [85, 92, 88, 70, 65, 95, 82, 88, 91, 74, 68, 88, 79, 90, 85]
    plot_histogram(scores, bins=10, title="Exam Score Distribution")