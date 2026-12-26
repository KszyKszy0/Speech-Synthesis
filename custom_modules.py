
import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomTransformerEncoderLayer(nn.TransformerEncoderLayer):

    def forward(
        self,
        src,
        src_mask=None,
        src_key_padding_mask=None
    ):

        x = src

        # Attention calculation
        attn_output, attn_weights = self.self_attn(
            x, x, x,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=True,
            average_attn_weights=False
        )

        # Residual connection + normalization
        x = self.norm1(x + self.dropout1(attn_output))

        # FFN
        x = self.norm2(x + self._ff_block(x))

        return x, attn_weights

class CustomTransformer(nn.Module):

    def __init__(
        self,
        embedding_size,
        attention_heads,
        transformer_hidden,
        transformer_dropout,
        transformer_layers
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            CustomTransformerEncoderLayer(
                d_model=embedding_size,
                nhead=attention_heads,
                dim_feedforward=transformer_hidden,
                dropout=transformer_dropout,
                batch_first=True
            )
            for i in range(transformer_layers)
        ])

    def forward(self, x, src_mask=None, src_key_padding_mask=None):

        all_attention = []

        for layer in self.layers:

            x, attention = layer(
                x,
                src_mask=src_mask,
                src_key_padding_mask=src_key_padding_mask
            )

            all_attention.append(attention)

        return x, all_attention