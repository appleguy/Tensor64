"""Weight-free Keras 3 graph of a routed (expert) decoder from config alone. One builder for every such model.
Stock layers except ExpertMix (choosing top_k of N by router score has no stock layer). Run with KERAS_BACKEND=torch."""
import keras, torch

@keras.saving.register_keras_serializable("t64")
class ExpertMix(keras.layers.Layer):
    """inputs: router scores, then one output per expert. Shape only; never executed."""
    def __init__(self, top_k, **kw):
        super().__init__(**kw); self.top_k = top_k
    def call(self, inputs): raise NotImplementedError("shape only")
    def compute_output_spec(self, inputs): return keras.KerasTensor(inputs[1].shape, inputs[1].dtype)
    def get_config(self): return dict(super().get_config(), top_k=self.top_k)

def expert_graph(c):
    L = keras.layers
    width, heads = c["hidden_size"], c["num_attention_heads"]
    dim = c.get("head_dim") or width // heads
    with torch.device("meta"):
        ids = keras.Input((None,), dtype="int32", name="ids")
        table = L.ReversibleEmbedding(c["vocab_size"], width, tie_weights=c["tie_word_embeddings"], name="embed")
        x = table(ids)
        for i in range(c["num_hidden_layers"]):
            h = L.RMSNormalization(name=f"l{i}_norm1")(x)
            attn = L.GroupQueryAttention(dim, heads, c["num_key_value_heads"], use_bias=False, name=f"l{i}_attn")
            x = L.Add(name=f"l{i}_add1")([x, attn(h, h, use_causal_mask=True)])
            h = L.RMSNormalization(name=f"l{i}_norm2")(x)
            score = L.Dense(c["num_experts"], use_bias=False, name=f"l{i}_router")(h)
            outs = []
            for e in range(c["num_experts"]):
                gate = L.Dense(c["intermediate_size"], activation="silu", use_bias=False, name=f"l{i}_e{e}_gate")(h)
                up = L.Dense(c["intermediate_size"], use_bias=False, name=f"l{i}_e{e}_up")(h)
                m = L.Multiply(name=f"l{i}_e{e}_mul")([gate, up])
                outs.append(L.Dense(width, use_bias=False, name=f"l{i}_e{e}_down")(m))
            x = L.Add(name=f"l{i}_add2")([x, ExpertMix(c["top_k"], name=f"l{i}_mix")([score, *outs])])
        y = table(L.RMSNormalization(name="final_norm")(x), reverse=True)
    return keras.Model(ids, y, name="expert_graph")
