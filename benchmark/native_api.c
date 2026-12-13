/* Appended to the pinned upstream run.c by build_native.py. */
int initialize(char *weights, char *vocab, int *details, float *gamma) {
    build_transformer(&model, weights);
    build_tokenizer(&tokenizer, vocab, model.config.vocab_size);
    const char *words[] = {"good", "bad"};
    for (int j = 0; j < 2; j++) {
        int tokens[32], n = 0;
        encode(&tokenizer, (char *)words[j], 0, 0, tokens, &n);
        if (n != 1) return -1;
        word_ids[j] = tokens[0];
    }
    details[0] = model.config.dim;
    details[1] = model.config.seq_len;
    details[2] = word_ids[0];
    details[3] = word_ids[1];
    memcpy(gamma, model.weights.rms_att_weight + hook_layer * model.config.dim,
           model.config.dim * sizeof(float));
    return 0;
}

int tokenize_prompt(char *text, int *tokens) {
    int count;
    encode(&tokenizer, text, 1, 0, tokens, &count);
    return count;
}

void prefix(int *tokens, int count) {
    capture_pre = capture_post = direction = NULL;
    for (int pos = 0; pos < count; pos++) hooked_forward(&model, tokens[pos], pos);
}

float last_token(int token, int pos, float *pre, float *post, float *v, float alpha) {
    capture_pre = pre;
    capture_post = post;
    direction = v;
    additive_scale = alpha;
    float *logits = hooked_forward(&model, token, pos);
    return logits[word_ids[0]] - logits[word_ids[1]];
}

float reference_gap(int *tokens, int count) {
    float *logits = NULL;
    for (int pos = 0; pos < count; pos++) logits = forward(&model, tokens[pos], pos);
    return logits[word_ids[0]] - logits[word_ids[1]];
}
