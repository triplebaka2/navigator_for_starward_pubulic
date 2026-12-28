"""Build the optional x64 Windows SDK capture helper in a build staging folder."""
import os
from pathlib import Path
import subprocess
import sys


def build(folder):
    source = Path(__file__).resolve().parents[1] / 'native' / 'wgc_regions.cpp'
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    setup = next((p for key in ('ProgramFiles', 'ProgramFiles(x86)')
                  for p in sorted(Path(os.environ[key]).glob(
                      'Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat'), reverse=True)), None)
    if not setup:
        raise FileNotFoundError('MSVC x64 Build Tools')
    script = folder / 'compile_wgc.cmd'
    script.write_text(f'@call "{setup}"\n@if errorlevel 1 exit /b 1\n'
                      'cl /nologo /O2 /std:c++20 /EHsc /MT /LD /utf-8 wgc_regions.cpp '
                      '/link /OUT:wgc_regions.dll windowsapp.lib d3d11.lib user32.lib\n', encoding='mbcs')
    (folder / source.name).write_bytes(source.read_bytes())
    subprocess.run(['cmd.exe', '/d', '/c', '.\\' + script.name], cwd=folder, check=True)
    return folder / 'wgc_regions.dll'


if __name__ == '__main__':
    print(build(sys.argv[1]))
