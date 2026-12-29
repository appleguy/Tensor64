/* Sizes and alignments shared by the host ABI probe and the real consumer. */
enum { N1_HOST_WEIGHT_BYTES=700000, N1_HOST_LOGITS=2048 };
#define N1_LIVE_CPU_REGIONS(X) \
    X(resident, N1_RESIDENT_BYTES, 16) \
    X(state, sizeof(n1_state), _Alignof(n1_state)) \
    X(kv, sizeof(n1_kvb[N1_WIN/16*N1_KVN]), _Alignof(n1_kvb)) \
    X(activation, N1_ACTIVATION_BYTES, N1_ACTIVATION_ALIGNMENT) \
    X(weights, N1_HOST_WEIGHT_BYTES, 16) \
    X(logits, sizeof(float[N1_HOST_LOGITS]), 16)
