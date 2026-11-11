from pathlib import Path
s=Path('rsp_fine_vec2.S').read_text()
a='    lqv $v08,0,0,t3\n    vand $v09,$v08,$v23.e0\n    vadd $v10,$v03,$v09'
assert a in s
s=s.replace(a,'    lqv $v08,0,0,t3\n    addiu t2,t2,16\n    vand $v09,$v08,$v23.e0\n    addiu t3,t3,16\n    vadd $v10,$v03,$v09\n    addiu s2,s2,-1')
a='    sqv $v13,0,0,t4\n    addiu t2,t2,16\n    addiu t3,t3,16\n    addiu t4,t4,16\n    addiu s2,s2,-1'
assert a in s
s=s.replace(a,'    sqv $v13,0,0,t4\n    addiu t4,t4,16')
Path('rsp_fine_vec2_dual.S').write_text(s)
print('conservative SU/VU schedule')
