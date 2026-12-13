import torch
import torch.nn as nn
import numpy as np
import HP

class SpeechSynthesisModel(torch.nn.Module):
    def __init__(self, vocab_size=1000, max_seq_len=5000, 
        r=HP.REDUCE_FACTOR,
        embedding_size=HP.EMBEDDING_SIZE,
        mlp_hidden_size=HP.MLP_HIDDEN_SIZE,
        dropout_rate=HP.DROPOUT_RATE,
        attention_heads=HP.ATTENTION_HEADS,
        transformer_hidden=HP.TRANSFORMER_HIDDEN,
        transformer_dropout=HP.TRANSFORMER_DROPOUT,
        transformer_layers=HP.TRANSFORMER_LAYERS,
        mlp_lsm_hidden_size=HP.MLP_LSM_HIDDEN_SIZE,
        conv_size=HP.CONV_SIZE,
        conv_dropout_rate=HP.CONV_DROPOUT_RATE,
        mel_size=HP.MEL_SIZE):
        
        super().__init__()

        # Reduce factor
        self.r = r

        # First mel audio frame
        self.bos_frame = nn.Parameter(torch.randn(1, 1, mel_size) * 0.02)

        self.embed_layer = nn.Embedding(vocab_size, embedding_size)

        self.mlp_1 = nn.Linear(r * mel_size, mlp_hidden_size)
        self.relu_1 = nn.ReLU()
        self.dropout_1 = nn.Dropout(dropout_rate)
        self.mlp_2 = nn.Linear(mlp_hidden_size, mlp_hidden_size)
        self.relu_2 = nn.ReLU()
        self.dropout_2 = nn.Dropout(dropout_rate)
        self.mlp_3 = nn.Linear(mlp_hidden_size, embedding_size)
        # Transpose (1,2) because linear and torchaudio swap the order 

        # Encoder
        self.encoder = nn.TransformerEncoderLayer(embedding_size, attention_heads, transformer_hidden, transformer_dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(self.encoder, num_layers=transformer_layers)

        self.linear_post_transformer = nn.Linear(embedding_size, r * 2 * mel_size)
        self.linear_stop_prediction = nn.Linear(embedding_size, 1)

        self.mlp_lsm_1 = nn.Linear(r * mel_size, mlp_lsm_hidden_size)
        self.relu_lsm1 = nn.ReLU()
        self.mlp_lsm_2 = nn.Linear(mlp_lsm_hidden_size, mlp_lsm_hidden_size)
        self.relu_lsm2 = nn.ReLU()
        self.mlp_lsm_3 = nn.Linear(mlp_lsm_hidden_size, r * mel_size)

        self.conv1d_1 = nn.Conv1d(r * mel_size, conv_size, 5, padding=2)
        self.bn_conv_1 = nn.BatchNorm1d(conv_size)
        self.relu_conv_1 = nn.ReLU()
        self.dropout_conv_1 = nn.Dropout(conv_dropout_rate)
        self.conv1d_2 = nn.Conv1d(conv_size, conv_size, 5, padding=2)
        self.bn_conv_2 = nn.BatchNorm1d(conv_size)
        self.relu_conv_2 = nn.ReLU()
        self.dropout_conv_2 = nn.Dropout(conv_dropout_rate)
        self.conv1d_3 = nn.Conv1d(conv_size, conv_size, 5, padding=2)
        self.bn_conv_3 = nn.BatchNorm1d(conv_size)
        self.relu_conv_3 = nn.ReLU()
        self.dropout_conv_3 = nn.Dropout(conv_dropout_rate)
        self.conv1d_4 = nn.Conv1d(conv_size, conv_size, 5, padding=2)
        self.bn_conv_4 = nn.BatchNorm1d(conv_size)
        self.relu_conv_4 = nn.ReLU()
        self.dropout_conv_4 = nn.Dropout(conv_dropout_rate)
        self.conv1d_5 = nn.Conv1d(conv_size, r * mel_size, 5, padding=2)

        # Positional Encoding
        positional_encoding_lookup = torch.zeros(max_seq_len, embedding_size)

        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embedding_size, 2).float() * (-np.log(10_000) / embedding_size))

        positional_encoding_lookup[:, 0::2] = torch.sin(position * div_term)
        positional_encoding_lookup[:, 1::2] = torch.cos(position * div_term)
        positional_encoding_lookup = positional_encoding_lookup.unsqueeze(0)
        self.register_buffer("positional_encoding_lookup", positional_encoding_lookup)

    def forward(self, padded_text, pad_text_mask, padded_mels, pad_mel_mask):
        batch, text_len = padded_text.shape
        batch, mel_len, mel_channels = padded_mels.shape
        model_device = pad_mel_mask.device

        # Reducing factor groups r frames together
        pad_amount = (-mel_len) % self.r
        if pad_amount > 0:
            padding = torch.zeros(batch, pad_amount, mel_channels, device=model_device)
            padded_mels = torch.cat([padded_mels, padding], dim=1)

            extra_pad_mask = torch.ones(batch, pad_amount, dtype=torch.bool, device=model_device)
            pad_mel_mask = torch.cat([pad_mel_mask, extra_pad_mask], dim=1)

            mel_len += pad_amount

        grouped_mels = padded_mels.reshape(batch, mel_len // self.r, self.r * mel_channels)
            
        # A group is "padding" only if ALL frames in it are padding
        pad_mel_mask = pad_mel_mask.reshape(batch, mel_len // self.r, self.r)
        pad_mel_mask = pad_mel_mask.all(dim=-1)

        # First mel frame adding and masking 
        # One frame group from BOS prepend and the rest from padded mels
        bos_mask = torch.zeros(batch, 1, dtype=torch.bool, device=model_device)
        pad_mel_mask = torch.cat([bos_mask, pad_mel_mask], dim=1)

        batch_bos = self.bos_frame.repeat(1, 1, self.r).expand(batch, -1, -1)   # (B, 1, r*mel)
        grouped_mels = torch.cat([batch_bos, grouped_mels], dim=1)
        group_count = grouped_mels.size(1)

        text_preprocess = self.embed_layer(padded_text)

        audio_preprocess = self.mlp_1(grouped_mels)
        audio_preprocess = self.relu_1(audio_preprocess)
        audio_preprocess = self.dropout_1(audio_preprocess)
        audio_preprocess = self.mlp_2(audio_preprocess)
        audio_preprocess = self.relu_2(audio_preprocess)
        audio_preprocess = self.dropout_2(audio_preprocess)
        audio_preprocess = self.mlp_3(audio_preprocess)

        # Positional Encoding
        text_preprocess = text_preprocess + self.positional_encoding_lookup[:, :text_preprocess.size(1), :]
        audio_preprocess = audio_preprocess + self.positional_encoding_lookup[:, :audio_preprocess.size(1), :]

        transformer_input = torch.cat((text_preprocess, audio_preprocess), dim=1)
        padding_mask_combined = torch.cat((pad_text_mask, pad_mel_mask), dim=1)

        # We calculate total len by raw text size plus grouped size of audio
        total_len = text_len + group_count
        casual_mask = torch.triu(torch.ones(total_len, total_len, device=padded_text.device, dtype=torch.bool), diagonal=1)
        casual_mask[:text_len, :text_len] = False

        transformer_output = self.transformer(transformer_input, src_key_padding_mask=padding_mask_combined, mask=casual_mask)

        mu, log_var = torch.chunk(self.linear_post_transformer(transformer_output), chunks=2, dim=-1)
        stop_prediction = self.linear_stop_prediction(transformer_output)

        sigma = torch.exp(0.5 * log_var)
        dist = torch.distributions.Normal(loc=mu, scale=sigma)
        z_t = dist.rsample()

        lsm_data = self.mlp_lsm_1(z_t)
        lsm_data = self.relu_lsm1(lsm_data)
        lsm_data = self.mlp_lsm_2(lsm_data)
        lsm_data = self.relu_lsm2(lsm_data)
        y_first = self.mlp_lsm_3(lsm_data) + z_t

        transposed_conv_input = torch.transpose(y_first, 1, 2)
        conv_output = self.conv1d_1(transposed_conv_input)
        conv_output = self.bn_conv_1(conv_output)
        conv_output = self.relu_conv_1(conv_output)
        conv_output = self.conv1d_2(conv_output)
        conv_output = self.bn_conv_2(conv_output)
        conv_output = self.relu_conv_2(conv_output)
        conv_output = self.conv1d_3(conv_output)
        conv_output = self.bn_conv_3(conv_output)
        conv_output = self.relu_conv_3(conv_output)
        conv_output = self.conv1d_4(conv_output)
        conv_output = self.bn_conv_4(conv_output)
        conv_output = self.relu_conv_4(conv_output)
        conv_output = self.conv1d_5(conv_output)
        post_net_residual = torch.transpose(conv_output, 1, 2)
        y_second = y_first + post_net_residual

        '''
            OUTPUT SHAPE:
            y_first:  (batch, text_len + ceil((T+1)/r), r * mel_size)
            y_second: (batch, text_len + ceil((T+1)/r), r * mel_size)
            
            stop_prediction: (batch, text_len + ceil((T+1)/r), 1)

            mu:      (batch, text_len + ceil((T+1)/r), r * mel_size)
            log_var: (batch, text_len + ceil((T+1)/r), r * mel_size)
            sigma:   (batch, text_len + ceil((T+1)/r), r * mel_size)
            pad_amount: Number of padded-to-r mel spectograms
        '''
        return y_first, y_second, stop_prediction, mu, log_var, sigma, pad_amount

    @torch.no_grad()
    def infer(self, padded_text, prompt_mels, max_len=2000, stop_threshold=0.5, teacher_mels=None, use_mean=False, log=None):
        device = padded_text.device
        batch, text_len = padded_text.shape
        r = self.r
        mel_channels = prompt_mels.size(-1)

        text_preprocess = self.embed_layer(padded_text)
        text_preprocess = text_preprocess + self.positional_encoding_lookup[:, :text_len, :]

        batch_bos = self.bos_frame.expand(batch, -1, -1)
        generated_mels = torch.cat([batch_bos, prompt_mels], dim=1)  # raw frames, (1, T, mel_channels)

        init_len = generated_mels.size(1)
        pad_amount = (-init_len) % r
        if pad_amount > 0:
            pad = torch.zeros(batch, pad_amount, mel_channels, device=device)
            generated_mels = torch.cat([generated_mels, pad], dim=1)

        output_groups = []  # accumulate GROUPED (1,1,r*mel_channels) predictions

        if teacher_mels is not None:
            max_len = teacher_mels.size(1) // r

        for step in range(max_len):
            mel_len = generated_mels.size(1)
            grouped = generated_mels.reshape(batch, mel_len // r, r * mel_channels)

            audio_preprocess = self.mlp_1(grouped)
            audio_preprocess = self.relu_1(audio_preprocess)
            audio_preprocess = self.dropout_1(audio_preprocess)
            audio_preprocess = self.mlp_2(audio_preprocess)
            audio_preprocess = self.relu_2(audio_preprocess)
            audio_preprocess = self.dropout_2(audio_preprocess)
            audio_preprocess = self.mlp_3(audio_preprocess)

            grouped_len = mel_len // r
            audio_preprocess = audio_preprocess + self.positional_encoding_lookup[:, :grouped_len, :]

            transformer_input = torch.cat((text_preprocess, audio_preprocess), dim=1)
            total_len = text_len + grouped_len
            causal_mask = torch.triu(torch.ones(total_len, total_len, device=device, dtype=torch.bool), diagonal=1)
            causal_mask[:text_len, :text_len] = False

            transformer_output = self.transformer(transformer_input, mask=causal_mask)
            last_hidden = transformer_output[:, -1:, :]

            mu, log_var = torch.chunk(self.linear_post_transformer(last_hidden), chunks=2, dim=-1)
            stop_logit = self.linear_stop_prediction(last_hidden)

            sigma = torch.exp(0.5 * log_var)
            z_t = torch.distributions.Normal(loc=mu, scale=sigma).rsample()  # (1,1,r*mel_channels)

            lsm_data = self.mlp_lsm_1(z_t)
            lsm_data = self.relu_lsm1(lsm_data)
            lsm_data = self.mlp_lsm_2(lsm_data)
            lsm_data = self.relu_lsm2(lsm_data)
            next_group = self.mlp_lsm_3(lsm_data) + z_t   # (1, 1, r*mel_channels) -- STAYS grouped

            stop_prob = torch.sigmoid(stop_logit)
            if log is not None:
                log["sigma"].append(sigma.mean().item())    # amount of randomness
                log["stop"].append(stop_prob.item())        # wants to stop?
                log["change"].append((next_group - grouped[:, -1:]).abs().mean().item())  # output vs. last input

            if teacher_mels is None:
                if stop_prob.item() > stop_threshold and step > 3:
                    break
                feed = next_group.reshape(batch, r, mel_channels)   # its own output
            else:
                feed = teacher_mels[:, step*r:(step+1)*r]           # the real frames

            generated_mels = torch.cat([generated_mels, feed], dim=1)
            output_groups.append(next_group)

        y_first_grouped = torch.cat(output_groups, dim=1)  # (1, T'_generated, r*mel_channels)

        # Postnet on GROUPED form — matches forward() and matches conv1d_1's 160-channel weight
        transposed = torch.transpose(y_first_grouped, 1, 2)          # (1, 160, T')
        conv_output = self.conv1d_1(transposed)
        conv_output = self.bn_conv_1(conv_output); conv_output = self.relu_conv_1(conv_output)
        conv_output = self.conv1d_2(conv_output)
        conv_output = self.bn_conv_2(conv_output); conv_output = self.relu_conv_2(conv_output)
        conv_output = self.conv1d_3(conv_output)
        conv_output = self.bn_conv_3(conv_output); conv_output = self.relu_conv_3(conv_output)
        conv_output = self.conv1d_4(conv_output)
        conv_output = self.bn_conv_4(conv_output); conv_output = self.relu_conv_4(conv_output)
        conv_output = self.conv1d_5(conv_output)
        post_net_residual = torch.transpose(conv_output, 1, 2)       # (1, T', 160)

        y_second_grouped = y_first_grouped + post_net_residual       # (1, T', 160)

        # Ungroup to raw frames for the vocoder
        T_prime = y_second_grouped.size(1)
        y_second = y_second_grouped.reshape(batch, T_prime * r, mel_channels)  # (1, T'*r, 80)

        return y_second