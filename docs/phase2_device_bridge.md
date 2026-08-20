# Phase 2 디바이스 브릿지: WSL2 → Windows 연결 S26 (adb / on-device HTP)

개발 머신은 **WSL2**(systemd 활성)이고, S26 Ultra는 USB로 **Windows** 호스트에
연결돼 있습니다. on-device 실행(Milestone C)에는 WSL에서 `adb`에 접근할 수 있어야
합니다. Milestone A–B(분해, x86 QNN 정확도)는 디바이스가 **필요 없습니다**.

## 증상

`adb.exe`는 PATH에 있지만(`/mnt/c/adb/adb.exe`, `appendWindowsPath`로) 실행이
실패합니다:

```
/mnt/c/adb/adb.exe: cannot execute binary file: Exec format error
```

## 원인

systemd의 `systemd-binfmt.service`가 부팅 시 `/proc/sys/fs/binfmt_misc`를 다시
초기화하면서 WSL의 `WSLInterop` 핸들러를 지웁니다. 그 결과 디렉터리는 여전히
PATH에 있어도 Windows `.exe`를 WSL에서 실행할 수 없게 됩니다.

진단: `ls /proc/sys/fs/binfmt_misc/`에 `WSLInterop` 항목이 없고,
`cat /etc/wsl.conf`에 `[boot] systemd=true`가 보입니다.

```bash
ls /proc/sys/fs/binfmt_misc/
cat /etc/wsl.conf
```

## 해결책 1 — WSL interop 복구 (권장; PATH는 이미 동작)

`systemd-binfmt`가 매 부팅마다 다시 등록하도록 핸들러를 영구화합니다:

```bash
sudo tee /etc/binfmt.d/WSLInterop.conf >/dev/null <<'EOF'
:WSLInterop:M::MZ::/init:PF
EOF
sudo systemctl restart systemd-binfmt
```

지금 당장만 적용하려면(다음 `wsl --shutdown` 전까지 유효) 일회성으로:

```bash
sudo sh -c 'echo :WSLInterop:M::MZ::/init:PF > /proc/sys/fs/binfmt_misc/register'
```

확인:

```bash
adb.exe version && adb.exe devices
```

경로 참고: `adb.exe`(Windows 바이너리)는 `push`/`pull` 시 **Windows** 경로를
해석합니다. on-device 산출물은 Windows에서 보이는 디렉터리에 스테이징하세요(예:
빌드 출력을 `/mnt/c/qnn-stage/…`로 복사한 뒤 거기서 push).

## 문제 해결 체크리스트

두 에러는 원인이 다르므로 먼저 구분합니다.

| 증상 | 원인 | 조치 |
| --- | --- | --- |
| `cannot execute binary file: Exec format error` | interop(binfmt) 미등록 | 위 해결책 1 |
| `adb.exe: command not found` | PATH에 `/mnt/c/adb` 없음 (interop은 정상) | 아래 PATH 추가 |
| binfmt register 시 `echo: I/O error` | **이미 등록됨**(중복 거부) | 무시. 재실행 불필요 |

확인 순서:

```bash
cat /proc/sys/fs/binfmt_misc/WSLInterop
mount | grep /mnt/c
ls -la /mnt/c/adb/adb.exe
echo "$PATH" | tr ':' '\n' | grep /mnt/c
/mnt/c/adb/adb.exe devices
```

마지막 줄이 성공하면 interop은 정상이고 **PATH만 문제**입니다.

PATH가 비어 있는 이유: `/etc/environment`가 로그인 세션의 PATH를 통째로
덮어써서 WSL이 넣어준 Windows 경로가 사라집니다. 필요한 경로만 `~/.bashrc`에
다시 추가하면 됩니다.

```bash
echo 'export PATH="$PATH:/mnt/c/adb"' >> ~/.bashrc
source ~/.bashrc
```

## 부팅 시 자동 등록 (systemd 유닛)

`/etc/binfmt.d/WSLInterop.conf` 드롭인은 `systemd-binfmt`이 `static` + `inactive`
상태라 부팅 시 적용되지 않을 수 있습니다. 그래서 **WSLInterop을 부팅마다 다시
등록하는 oneshot 유닛**을 설치해 두었습니다. `systemd-binfmt` **이후에** 실행되는
것이 핵심입니다(그 서비스가 항목을 지우는 주체이므로, 먼저 등록하면 다시 지워짐).

설치된 파일:

- `/usr/local/sbin/wsl-interop-register` — 이미 등록돼 있으면 아무것도 하지 않는
  멱등 스크립트
- `/etc/systemd/system/wsl-interop.service` — `After=systemd-binfmt.service`,
  `Type=oneshot`, `WantedBy=multi-user.target`

상태 확인 및 수동 실행:

```bash
systemctl is-enabled wsl-interop.service
systemctl status wsl-interop.service
sudo systemctl start wsl-interop.service
```

검증 방법(WSLInterop을 일부러 지우고 유닛이 복구하는지 확인):

```bash
echo -1 | sudo tee /proc/sys/fs/binfmt_misc/WSLInterop
sudo systemctl start wsl-interop.service
cat /proc/sys/fs/binfmt_misc/WSLInterop
adb.exe devices
```

만약 유닛이 없는 환경이라면 해결책 1의 일회성 등록을 실행하면 됩니다.

## 해결책 2 — 네이티브 Linux adb → TCP로 Windows adb 서버 연결 (대안)

interop을 복구할 수 없을 때만 사용합니다.

1. Windows(PowerShell)에서 adb 서버를 모든 인터페이스에 바인딩:
   ```
   adb kill-server
   adb -a nodaemon server start
   ```
2. WSL — 네이티브 Linux adb 클라이언트를 설치하고 Windows 서버를 가리키게 함:
   ```bash
   sudo apt-get install -y adb
   export ADB_SERVER_SOCKET=tcp:$(ip route show default | awk '{print $3}'):5037
   adb devices
   ```
   WSL2 **mirrored** 네트워킹(`%USERPROFILE%\.wslconfig`의
   `networkingMode=mirrored`)이면 `tcp:localhost:5037`을 쓰고 `-a`는 생략합니다.

이 머신은 기본 NAT 네트워킹(`.wslconfig` 없음)이라, mirrored를 켜지 않는 한 위의
게이트웨이 IP 방식이 적용됩니다.

## on-device HTP 실행 (검증됨)

디바이스 **SM-S948N**(Galaxy S26 Ultra, SoC **SM8850** = Snapdragon 8 Elite Gen 5
= **Hexagon V81**)에서 적용·검증했습니다.

측정 대상은 **실제 Qwen3-1.7B layer 0 `q_proj`**(2048→2048)이며, calibration은
평가 입력과 **다른 프롬프트**에서 뽑아 held-out으로 분리했습니다
(`experiments/history/phase2/scripts/export_demo_linear.py --from-model`).

| 실행 위치 | W8A16 결과 |
| --- | --- |
| 실기기 Hexagon V81 | FP32 대비 relative RMS **0.55%** |
| x86 HTP 에뮬레이션 | FP32 대비 relative RMS **0.66%** |

> 주의: 실기기 출력과 x86 HTP 에뮬레이션 출력은 **비트 단위로 동일하지 않습니다**
> (max\|diff\| 3.2e-3). x86 수치는 근사 지표일 뿐이며, 배포 정확도 주장은 실기기
> 측정으로 확인해야 합니다.
>
> 랜덤 가우시안 weight로 측정하면 outlier 채널이 없어 저비트 양자화가 실제보다
> 쉬워 보입니다. 양자화 수치는 반드시 `--from-model`로 측정하세요.

push할 아티팩트(SoC = V81 기준):

- `bin/aarch64-android/qnn-net-run`
- `lib/aarch64-android/`: `libQnnHtp.so`, `libQnnHtpPrepare.so`,
  `libQnnHtpV81Stub.so`, `libQnnSystem.so`, `libQnnModelDlc.so`
- `lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so` (DSP skel; unsigned PD로 동작)
- 양자화된 `.dlc`, 입력 `.raw`, 그리고 경로가 **on-device** 경로인
  `input_list.txt`

`adb.exe`는 Windows 바이너리이므로 파일을 Windows에서 보이는 디렉터리
(`/mnt/c/qnn-stage` = `C:\qnn-stage`)에 스테이징하고 Windows 경로로 push합니다:

```bash
adb.exe push C:/qnn-stage /data/local/tmp/
adb.exe shell "chmod +x /data/local/tmp/qnn-stage/qnn-net-run"
adb.exe shell "cd /data/local/tmp/qnn-stage && \
  LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=. \
  ./qnn-net-run --backend libQnnHtp.so --dlc_path model_w8a16.dlc \
  --input_list input_list.txt --output_dir out"
adb.exe pull /data/local/tmp/qnn-stage/out C:/qnn-stage/out
```

참고: 양자화 DLC는 **HTP** backend가 필요합니다(CPU backend는 INT
`FullyConnected`를 거부). 정상적으로 출력되는 `Failed in cacheSelection` /
`LIBNATIVE` 로그는 무시해도 됩니다. `ADSP_LIBRARY_PATH`는 push한
`libQnnHtpV81Skel.so`를 가리켜야 합니다.
