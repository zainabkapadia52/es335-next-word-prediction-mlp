# es335-next-word-prediction-mlp

ES335 (Machine Learning) Assignment 3, in three parts.

## 1. Next-word prediction with an MLP

An MLP language model with learned word embeddings, trained on two very different kinds of text:

| Dataset | Folder | Kind of text |
|---|---|---|
| *The Adventures of Sherlock Holmes* | `Dataset_1_SherlockHolmes/` | Natural language |
| Linux kernel source | `Dataset_2_LinuxKernel/` | Structured code |

For Sherlock Holmes, eight variants compare **context size** (3 or 5 words), **embedding size** (32 or 64) and **activation** (ReLU or tanh). Each `mlp_ctx*_emb*_*` folder holds the notebook, training curve, embedding visualisation (t-SNE) and a training summary. `Task_1.md` compares the two datasets.

Each dataset also has a Streamlit text generator: `dataset1_app.py` (Sherlock Holmes) and `dataset2_app.py` (Linux kernel). Links to the deployed apps are in `Task_1.md`.

```bash
pip install streamlit torch numpy pandas pillow
streamlit run dataset1_app.py
```

## 2. Regularization and class imbalance (`Q2.ipynb`)

MLPs with early stopping, L1 and L2 regularization, compared with logistic regression on polynomial features, plus the effect of class imbalance on the metrics.

## 3. MNIST experiments (`task3/ques3.ipynb`)

- An MLP compared with random forest and logistic regression on MNIST (accuracy, F1, confusion matrices)
- t-SNE of hidden-layer features from trained and untrained models
- Testing the MNIST-trained MLP on Fashion-MNIST
- A CNN compared with pretrained MobileNetV2 and EfficientNet
