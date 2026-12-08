"""Create the daily parent with a protected ACL from the instant of creation.

Like the existing verifier this assumes no hostile concurrent rename or ACL
mutation.  Existing directories are never modified or granted initialization.
"""
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys


def provision(parent):
    from durable_serve import _ACL_CHECK, verify_directory
    from practice_room.application.bootstrap import _check_local_path

    parent = Path(parent)
    if sys.platform != 'win32' or not parent.is_absolute() or not parent.parent.is_dir():
        raise RuntimeError('local parent unavailable')
    _check_local_path(parent)
    if ctypes.windll.kernel32.GetDriveTypeW(str(Path(parent.anchor))) != 3:
        raise RuntimeError('fixed local disk required')
    # Reuse the production verifier's exact ancestor checks before creation.
    ancestor_checks = _ACL_CHECK[_ACL_CHECK.index(' $ancestor ='): _ACL_CHECK.rfind('\n}')]
    script = ("$ErrorActionPreference='Stop'\n"
              "Import-Module ($env:SystemRoot + '\\System32\\WindowsPowerShell\\v1.0\\Modules\\Microsoft.PowerShell.Security\\Microsoft.PowerShell.Security.psd1')\n"
              "$p=$env:PRACTICE_ACL_PATH\n"
              "$me=[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value\n"
              "$trusted=@($me,'S-1-5-18','S-1-5-32-544','S-1-3-4',"
              "'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')\n"
              + ancestor_checks + "\nWrite-Output $me\n")
    env = os.environ.copy()
    env['PRACTICE_ACL_PATH'] = str(parent)
    sid = subprocess.check_output(['powershell.exe', '-NoLogo', '-NoProfile', '-NonInteractive',
                                   '-Command', script], env=env, stderr=subprocess.DEVNULL,
                                  text=True).strip()
    if not sid.startswith('S-1-') or any(c not in 'S-0123456789' for c in sid):
        raise RuntimeError('user identity unavailable')
    if os.path.lexists(parent):
        verify_directory(parent / 'room', parent, not os.path.lexists(parent / 'room'))
        return False

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [('length', wintypes.DWORD), ('descriptor', wintypes.LPVOID),
                    ('inherit_handle', wintypes.BOOL)]

    advapi = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    convert = advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.LPVOID),
                        ctypes.POINTER(wintypes.DWORD)]
    convert.restype = wintypes.BOOL
    create = kernel.CreateDirectoryW
    create.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(SecurityAttributes)]
    create.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [wintypes.HLOCAL]
    descriptor = wintypes.LPVOID()
    if not convert(f'O:{sid}D:P(A;OICI;FA;;;{sid})', 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        attrs = SecurityAttributes(ctypes.sizeof(SecurityAttributes), descriptor, False)
        if not create(str(parent), ctypes.byref(attrs)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.LocalFree(descriptor)
    _check_local_path(parent)
    verify_directory(parent / 'room', parent, True)
    return True
