import torch
from sklearn.metrics import f1_score


class EarlyStopping:
    def __init__(self, patience=3):
        self.patience = patience
        self.best_score = None
        self.counter = 0
        self.best_model = None

    def step(self, score, model):
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.counter = 0
            self.best_model = model.state_dict()
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
            return False


def calculate_macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")
