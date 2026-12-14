# ML Background

My solutions to 26 beginner machine learning problems from
[NeetCode](https://neetcode.io), written from scratch with NumPy and PyTorch.

## Setup

This project uses [pixi](https://pixi.sh) to manage the environment.

```bash
pixi install
```

## Usage

```bash
pixi run test     # run all tests
pixi run lint     # check code style
pixi run format   # format code
pixi run lab      # open JupyterLab
```

## Structure

Each problem has a solution file and a test file inside its topic folder:

```
01-foundations/
├── gradient_descent.py
└── test_gradient_descent.py
```

## Progress

### 01 · Foundations
- [x] Gradient Descent
- [x] Sigmoid and ReLU
- [x] Softmax
- [ ] Cross Entropy Loss

### 02 · Linear Models
- [ ] Linear Regression Forward
- [ ] Linear Regression Training
- [ ] Single Neuron

### 03 · Backpropagation and MLPs
- [ ] Backpropagation
- [ ] Multi Layer Backpropagation
- [ ] MLP from Scratch
- [ ] Weight Initialization

### 04 · PyTorch and Normalization
- [ ] Basics of PyTorch
- [ ] Layer Normalization
- [ ] Batch Normalization
- [ ] RMS Normalization

### 05 · Training
- [ ] Training Loop
- [ ] Training Diagnostics
- [ ] Dead ReLU Detector
- [ ] Handwritten Digit Classifier

### 06 · NLP
- [ ] Word Embeddings
- [ ] NLP Intro
- [ ] Sentiment Analysis

### 07 · Transformers
- [ ] Positional Encoding
- [ ] Self Attention
- [ ] Multi Headed Self Attention
- [ ] Transformer Block

## License

[Apache 2.0](LICENSE)