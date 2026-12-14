DATASET DOWNLOAD & MANAGEMENT UTILITY



This project contains Python scripts designed to download, inspect, and extract datasets from sources like Figshare and AWS S3 (supporting partial byte-range downloads and remote ZIP file manipulation).



PREREQUISITES

- Python 3.8 or higher installed on your system.

- Visual Studio Code or any preferred terminal interface.



PROJECT SETUP & INSTALLATION GUIDE (WINDOWS)



1. Open your project folder in your terminal or Visual Studio Code.



2. Create a Python Virtual Environment (.venv):

   Run the following command in your terminal to create a local virtual environment:

   python -m venv .venv



3. Activate the Virtual Environment:

   - If using PowerShell:

     .\.venv\Scripts\Activate.ps1

     (Note: If you encounter an execution policy restriction, run: Set-ExecutionPolicy Unrestricted -Scope Process)

   - If using Command Prompt (CMD):

     .venv\Scripts\activate.bat



4. Install Required Dependencies:

   With your virtual environment active, install all required third-party libraries:

   pip install -r requirements.txt

# DataSet Refernce Table

| Paper | DataSet | Type | Notes | Source |
| :--- | :--- | :--- | :--- | :--- |
| AutoPollS | COCO8 | Annotated Images | Generic model for pretraining YOLO | [Link](https://docs.ultralytics.com/datasets/detect/coco8) |
| AutoPollS | Alpine Meadow | Manually Annotated Images | Very big files | [Link](https://zenodo.org/records/19360800) |
| CNN | AMI_traps | Manually Annotated Images | Images taken in lab, a lot of insect species | [Link](https://zenodo.org/records/11358689) |
| CNN | Ecostack | Manually Annotated Images | | [Link](https://zenodo.org/records/7395752) |
| CNN | iNat_2017 insecta / iNat_2017 plantea | Annotated Images | Very big file (189GB) | [Link](https://github.com/visipedia/inat_comp/blob/master/2017/README.md#Data) |
| CNN | Insect Detect DIY | Annotated Images | Very Basic, but useful for a quick training | [Link](https://zenodo.org/records/7725941) |
| CNN | Insect Detection Time-lapse | Annotated Images | **Download not working** | [Link](https://vision.eng.au.dk/mie/) |
| CNN | Trap Motion-Based Compression | Video with tracking info | **Download really slow** | [Link](https://bridges.monash.edu/articles/dataset/Insect_Camera_Trap_Motion-Based_Compression_and_Tracking_Dataset/31645966) |
| Spatial Monitoring | Spatial Monitoring | Video and Annotated Images | They annotated the frame of the videos where the is an insect, not the video it self | [Link](https://bridges.monash.edu/articles/dataset/Spatial_Monitoring_and_Insect_Behavioural_Analysis_Dataset/21533760) |


| High Quality Crop | RGB Crop | Low Mode (ms) | Normal Mode (ms) | High Mode (ms) | Avg (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| False | False | 100.94 | 97.76 | 100.16 | **99.62** |
| False | True | 101.90 | 98.86 | 100.21 | **100.32** |
| True | False | 101.83 | 99.32 | 101.62 | **100.92** |
| True | True | 105.91 | 98.48 | 100.84 | **101.75** |


## 3. RGB vs. Grayscale Direct Comparison (Overall)

| Model | HQ Crop | Inf Time | Inf FPS | Strm FPS | Det Rec | Prec | Rec | F1 | Acc | AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RGB** (`yolo11n_cls_combined_cls_binary_rgb`) | Yes (`HQ1`) | 139.56s | 95.9 | 20.0 | 94.55% | 91.99% | 93.19% | 92.59% | 90.89% | 95.66% |
| **RGB** (`yolo11n_cls_combined_cls_binary_rgb`) | No (`HQ0`) | 140.51s | 95.2 | 20.0 | 94.55% | 92.23% | 93.32% | 92.77% | 91.13% | 95.70% |
| **Gray** (`yolo11n_cls_combined_cls_binary`) | Yes (`HQ1`) | 129.48s | 103.4 | 20.0 | 94.55% | 86.23% | 42.63% | 57.06% | 60.85% | 78.32% |
| **Gray** (`yolo11n_cls_combined_cls_binary`) | No (`HQ0`) | 128.02s | 104.5 | 20.0 | 94.55% | 89.21% | 27.48% | 42.02% | 53.73% | 75.08% |