# 🧠 PruneGNN

Structured Pruning for Graph Neural Network (GNN) models to accelerate inference without significantly sacrificing accuracy.

## 📌 Description

This project introduces a framework that combines structured pruning techniques with architectural optimizations for GNNs, with a focus on improving sparse matrix-matrix multiplication (SpMM) performance.

## 🚀 Features

- Node classification using GCN,GIN and GAT
- Structured pruning (channel, layer, group)
- CUDA-based SpMM acceleration
- Benchmarking inference time and accuracy
- Support for Cora, PubMed, Citeseer, NELL, Flickr, Yelp datasets

## 🛠️ Tech Stack

- Python 3.10
- PyTorch 2.1.0+cu121
- PyTorch Geometric (PyG)
- torch-scatter
- cuGraph & cuDF
- CUDA 12.1

## 📊 Conclusions

- PruneGNN effectively combines structured sparse training with SIMD optimization.
- PruneGNN provides a scalable solution for accelerating GNNs on modern GPUs.
- PruneGNN Achives 2× speedup in inference



## 🧪 Run the Code

```bash
git clone https://github.com/gelarehng/PruneGNN.git
cd PruneGNN
conda activate prune-gnn
python train.py --dataset cora --pruning_type structured --algorithm l1norm
