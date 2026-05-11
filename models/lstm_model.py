import torch
import torch.nn as nn

class LSTMModel(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_layers, forecast_len):
        super(LSTMModel, self).__init__()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, forecast_len)

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.fc(out)

        return out