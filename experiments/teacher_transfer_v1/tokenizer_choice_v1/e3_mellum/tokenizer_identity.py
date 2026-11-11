"""Frozen identities for the E3 v2 P16 and closure-fit Mellum C16 arms."""

CONTROLS = ('<|t64_bos|>', '<|t64_eos|>', '<|t64_eot|>', '<|t64_pad|>',
            '<|t64_system|>', '<|t64_user|>', '<|t64_assistant|>',
            '<|t64_think_start|>', '<|t64_think_end|>')
EXPECTED = {
    'p16': ('21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c',
            'experiments/g2b_tokenizer/p1_v1/receipt.json'),
    'c16': ('cc507f83151fdac44a993b076afc034b7a2eda97c940a40657f9b57b3910ce14',
            'tokenizer_choice_v4/Mellum2-16384/receipt.json; build_closure_fit'),
}


def verify_identity(arm, file_sha256, tokenizer):
    expected_sha, provenance = EXPECTED[arm]
    if file_sha256 != expected_sha:
        raise ValueError(f'{arm} tokenizer SHA does not match frozen E3 v2 identity')
    size = tokenizer.get_vocab_size(with_added_tokens=True)
    controls = {name: tokenizer.token_to_id(name) for name in CONTROLS}
    if size != 16384 or controls != dict(zip(CONTROLS, range(9))):
        raise ValueError(f'{arm} tokenizer vocabulary or control IDs mismatch')
    return {'sha256': file_sha256, 'provenance': provenance,
            'vocab_size': size, 'control_ids': controls}
