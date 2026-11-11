from pathlib import Path
import subprocess,time
rom='neural_life_v22_512x480i_cachefix.z64'
out=Path('/Volumes/NVM/Tensor64-Private/working/neural-life-v22-480i-cachefix-ares-20261022')
out.mkdir(exist_ok=True)
import shutil
shutil.copy2(rom,out/rom)
f=(out/'ares.log').open('w')
a=['/Applications/ares.app/Contents/MacOS/ares','--system','Nintendo 64','--no-file-prompt','--setting','Audio/Driver=None','--setting','Video/Driver=Metal','--setting','Video/Blocking=false','--setting','Video/ThreadedRenderer=true','--setting','Nintendo64/ExpansionPak=true',rom]
p=subprocess.Popen(a,cwd=out,stdout=f,stderr=subprocess.STDOUT)
time.sleep(10)
p.terminate()
p.wait(timeout=5)
f.close()
print((out/'ares.log').read_text()[-3000:])
