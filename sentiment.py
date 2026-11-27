import html
import re

from torch import nn


LABELS = ["negative", "positive"]
HTML_TAG = re.compile(r"<[^>]+>")


def clean_review(text):
    return " ".join(HTML_TAG.sub(" ", html.unescape(text)).split())


class SentimentNetwork(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, len(LABELS)),
        )

    def forward(self, features):
        return self.layers(features)
