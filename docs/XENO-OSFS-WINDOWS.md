# xeno-osfs on Windows: what works without a kernel driver

Date: 2026-12-13. Machine: Windows, CPU only, MinGW gcc 15.2.0, Python 3.10.4.
Upstream source: https://github.com/bahira/xeno-osfs, checked out at commit
`ecaf402a817edbb8760d513a11e66d1ad25e4a5a` (shallow clone).

## Verdict

**It works on this machine today, with no driver and no admin rights.** The Windows
mechanism is entirely user-mode: a DLL injected into a child process that IAT-hooks
`CreateFileW/A`, `ReadFile` and `CloseHandle`. WinFsp and Dokan are not involved and are
not installed here.

What this is *not*: a mounted filesystem. The claim "any app reads .xeno files unchanged"
only holds for a process started through the `xenofs.exe` launcher, and only for apps
that import the file APIs through their IAT normally. A true transparent mount (any app,
any path, no launcher) would need a filesystem driver (WinFsp, Dokan or ProjFS). The
project does not implement one: the README states the ProjFS backend is *not
implemented* because it needs administrator rights and `projectedfslib.h`.

## The mechanism (from the source)

- `osfs/win/xenofs_win.c`: on `DLL_PROCESS_ATTACH` it walks every loaded module's import
  table (`patch_iat`) and replaces the IAT slots for `CreateFileW`, `CreateFileA`,
  `ReadFile`, `CloseHandle` with its hooks. It never hooks `kernel32`, `kernelbase` or
  `ntdll` themselves, so it does not recurse.
- `hook_CreateFileW/A`: if the real open fails with `INVALID_HANDLE_VALUE` for a
  read-only `OPEN_EXISTING`, it retries the same path with `.xn27` then `.xeno`
  appended. `XNF2` containers are served lazily: the container is mapped, a temp file
  of the original size is created and mapped, and `hook_ReadFile` decodes only the
  32 KiB blocks actually read. `XN27` containers are fully decompressed into a temp
  file eagerly. `XN2G` containers are **not** understood by the Windows hook.
- `osfs/win/xenofs_launcher.c`: `xenofs.exe <program> [args...]` creates the target
  suspended, writes `xenofs.dll`'s path into it, runs `LoadLibraryW` there with
  `CreateRemoteThread`, then resumes it. No service, no driver, no elevation.

## What is installed

```
Test-Path 'C:\Program Files\WinFsp'   -> False
Test-Path 'C:\Program Files\Dokan'    -> False
Get-ChildItem C:\Windows\System32 -Filter 'WinFsp*'   -> (nothing)
Get-ChildItem C:\Windows\System32 -Filter 'dokan*'    -> (nothing)
Get-Service | Where Name -match 'winfsp|dokan|xeno'   -> (nothing)
where.exe winfsp-x / dokan                           -> (not found)
```

Present and used: MinGW gcc 15.2.0 (`C:\ProgramData\mingw64\mingw64\bin\gcc.exe`) and
Python 3.10.4 (`C:\Python310\python.exe`).

## What works TODAY (demonstrated)

Build (all three exit 0):

```
cd C:\Users\Yuri\AppData\Local\Temp\xeno-osfs\osfs\win
gcc -O2 -mavx2 -mbmi2 -mfma -shared -I..\..\core -o xenofs.dll xenofs_win.c -lpsapi
gcc -O2 -o xenofs.exe xenofs_launcher.c
gcc -O2 -mavx2 -o xenofs_pack.exe ..\xenofs_pack.c
```

Fixtures (4 MiB each): `z.bin` = zeros; `w.bin` = 2M bf16 samples of N(0, 0.02),
seeded. Original SHA-256 recorded before packing:

```
z.bin  BB9F8DF61474D25E71FA00722318CD387396CA1736605E1248821CC0DE3D3AF8
w.bin  AA486870710153C38B8B1994413D51222B5ECC730CD36C38682F431C43AE28FD
```

Packing to XNF2 (`-v7`), then the originals were deleted:

```
_t\z.bin : 4194304 o -> 3150361 o (75.11%) v7 shift=0 couv=100.0% -> _t\z.bin.xeno
_t\w.bin : 4194304 o -> 3151249 o (75.13%) v7 shift=0 couv=100.0% -> _t\w.bin.xeno
```

Baseline without the launcher (plain python, original gone):

```
C:\Python310\python.exe -c "open('_t/z.bin','rb')"
FileNotFoundError: [Errno 2] No such file or directory: '_t/z.bin'
```

Read back through `xenofs.exe` (transparent `open()` in Python, hashed inside the
hooked process):

```
.\xenofs.exe C:\Python310\python.exe -c "...sha256 of open('_t/z.bin','rb').read()..."
4194304 BB9F8DF61474D25E71FA00722318CD387396CA1736605E1248821CC0DE3D3AF8   exit=0

.\xenofs.exe C:\Python310\python.exe -c "...sha256 of open('_t/w.bin','rb').read()..."
4194304 AA486870710153C38B8B1994413D51222B5ECC730CD36C38682F431C43AE28FD   exit=0
```

Both hashes equal the pre-packing hashes: the content is bit-exact. Passthrough still
works for ordinary files:

```
.\xenofs.exe C:\Python310\python.exe -c "print(open('_t/plain.txt').read())"
plain passthrough
```

| Claim | Check | Evidence | Verdict |
|---|---|---|---|
| No driver needed on Windows | source + install probe | IAT hook + CreateRemoteThread launcher; no WinFsp/Dokan present | TRUE |
| Transparent read of XNF2 is bit-exact | SHA-256 before/after | BB9F... and AA48... both match | TRUE |
| Needs the launcher | plain python on deleted original | FileNotFoundError | TRUE |
| Ordinary files unaffected | read plain.txt through launcher | "plain passthrough" | TRUE |
| It is a real mounted filesystem | README + source | no driver, per-process hook only | FALSE |

## What would need a driver install

Nothing for the demonstrated path. A driver (WinFsp or Dokan, or ProjFS which needs
admin) would only be needed to get a true filesystem mount visible to *every* process
without a launcher. xeno-osfs does not provide such a backend, so installing one would
not by itself make it work: the mount logic does not exist in this project.

## Limits and risks

- The hook is IAT-based: statically linked apps, direct syscalls, or tools that probe
  `GetFileAttributesW` first (e.g. certutil) bypass it. The source itself notes this.
- Only XNF2 (`.xeno`) and XN27 (`.xn27`) are served. This repo's `xenofs_pack.exe`
  generic mode writes XN2G, which the Windows hook cannot read; XN27 generation needs
  the `xeno` CLI from the XENO monorepo, which is not published here.
- DLL injection via `CreateRemoteThread` is the same technique malware uses; some AV
  products may flag or block `xenofs.exe`/`xenofs.dll`.
- The lazy XNF2 path writes decoded pages into a temp file, so disk space in `%TEMP%`
  equal to the original size is required (private commit stays flat).
- No kernel driver was installed, no installer was downloaded, no admin rights used.
