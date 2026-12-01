"""Fail-closed classification for GPU1 desktop processes; no lease mutation."""
import ntpath

DESKTOP_NAMES=frozenset({'dwm.exe','shellhost.exe','windowsterminal.exe','crossdeviceresume.exe','startmenuexperiencehost.exe','searchhost.exe','explorer.exe','shellexperiencehost.exe','phoneexperiencehost.exe','microsoft.cmdpal.ui.exe','textinputhost.exe','powertoys.peek.ui.exe','systemsettings.exe','taskmgr.exe','pickerhost.exe'})
DESKTOP_ROOTS=('c:\\windows\\','c:\\program files\\windowsapps\\','c:\\users\\tech\\appdata\\local\\powertoys\\')
def blockers(rows,uuid,job_pids):
    bad=[]
    for row in rows:
        if len(row)<3:raise ValueError('incomplete GPU process record')
        if row[0].strip()!=uuid:continue
        try:pid=int(row[1].strip())
        except ValueError as e:raise ValueError('invalid GPU PID') from e
        path=ntpath.normcase(ntpath.normpath(row[2].strip()))
        if pid in job_pids or ntpath.basename(path) not in DESKTOP_NAMES or not path.startswith(DESKTOP_ROOTS):bad.append(row)
    return bad
