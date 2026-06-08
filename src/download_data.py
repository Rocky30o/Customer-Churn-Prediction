import os
import urllib.request

def download_dataset():
    """
    Downloads the IBM Telco Customer Churn dataset from a raw GitHub repository
    and saves it to the local 'data' directory.
    """
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    save_path = os.path.join(data_dir, "Telco-Customer-Churn.csv")
    
    # Create data directory if it doesn't exist
    if not os.path.exists(data_dir):
        print(f"Creating directory: {data_dir}")
        os.makedirs(data_dir)
        
    print(f"Downloading dataset from: {url}")
    try:
        # Download the file
        urllib.request.urlretrieve(url, save_path)
        print(f"Dataset successfully downloaded and saved to: {save_path}")
        
        # Verify size
        file_size = os.path.getsize(save_path)
        print(f"Downloaded file size: {file_size / 1024:.2f} KB")
        return True
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return False

if __name__ == "__main__":
    download_dataset()
