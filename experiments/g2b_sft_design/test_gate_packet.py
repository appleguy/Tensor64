import pytest
from experiments.g2b_sft_design.gate_packet import prepare


def test_blind_and_eos_cap_and_repetition():
    row={'id':'G1','question':'Question?','answer_cap_tokens':3}
    def decode(row,mode):
        return ([7,1],'answer','eos') if mode=='primary' else ([4,5,6],'one two three four one two three four one two three four','cap')
    public,private=prepare([row],decode,1)
    assert public[0].keys()=={'blind_id','question','answer'}
    assert public[0]['blind_id']==private[0]['blind_id'] and private[0]['primary']['eos']
    assert private[0]['greedy_severe_repetition']
    with pytest.raises(ValueError,match='termination'):
        prepare([row],lambda r,m: ([4,5,6],'x','eos'),1)
    with pytest.raises(ValueError,match='termination'):
        prepare([row],lambda r,m: ([4,1,6],'x','cap'),1)
