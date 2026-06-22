# Shelf Object Detection and Occupancy Analysis

This repository contains a production-ready Computer Vision application designed for real-time retail shelf monitoring, object counting, and occupancy analysis. By combining spatial image processing filters with robust classification techniques, the system evaluates shelf status under challenging store environment conditions.

## 🚀 Key Features
* **Real-Time Visual Processing:** Captures live camera frames or continuous images to draw targeted regions of interest (ROI) around shelves.
* **Advanced Preprocessing Pipeline:** Integrates adaptive contrast adjustment (CLAHE) and Gaussian smoothing to eliminate dynamic light reflections and metallic glare from products.
* **Feature Extraction Core:** Analyzes edge distributions and pixel intensity changes to form robust structural descriptors for classification.
* **Decision Optimization:** Built with a focus on solving operational bottlenecks, classifying shelf slots into clear states: *Full*, *Partially Full*, or *Empty*.

## 🛠️ Project Structure
* **`rafnesnetespit.py` / Core Script:** The main pipeline that orchestrates video/image ingestion, executes image processing matrices, and renders bounding overlays with status texts.
* **Dataset & Metadata:** Structured parameters optimized to build a balanced dataset handling edge variance and texture noise.

## 📊 Evaluation Matrix
The model monitors live precision metrics (Precision, Recall, and F1-Score) to prevent false-positives caused by shadowed or deep empty spaces on shelves:

| Class ID | Target State | Visual Indicator | Operational Meaning |
| :---: | :--- | :---: | :--- |
| **2** | Full | Green Box | Optimal inventory level |
| **1** | Partially Full | Yellow/Orange Box | Moderate level, monitoring suggested |
| **0** | Empty | Red Box | Stock depletion detected |

## 💻 Tech Stack
* Python 3
* OpenCV (Computer Vision Framework)
* NumPy (Matrix Operations)
* Matplotlib (Data Visualization)
