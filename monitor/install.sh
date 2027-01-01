#!/usr/bin/env bash
# 원격 수집기와 이 컴퓨터의 대시보드를 systemd 사용자 서비스로 설치한다.
# 사용법: bash monitor/install.sh SSH_호스트
set -euo pipefail
remote=${1:?SSH 호스트를 지정하세요}
here=$(cd "$(dirname "$0")" && pwd)
port=${PORT:-8642}
address=$(ssh -G "$remote" | awk '$1 == "hostname" { print $2 }')

unit() {
  cat <<UNIT
[Unit]
Description=ECAM 머신 부하 $1
StartLimitIntervalSec=0

[Service]
ExecStart=/usr/bin/python3 $2
Restart=always
RestartSec=3
Nice=10

[Install]
WantedBy=default.target
UNIT
}

ssh "$remote" 'mkdir -p ~/.local/share/ecam ~/.config/systemd/user'
scp -q "$here/ecam.py" "$remote:.local/share/ecam/ecam.py"
unit 수집기 "%h/.local/share/ecam/ecam.py --name $remote --host $address --port $port" |
  ssh "$remote" 'cat > ~/.config/systemd/user/ecam.service
    systemctl --user daemon-reload && systemctl --user enable ecam && systemctl --user restart ecam'

mkdir -p ~/.config/systemd/user
unit 대시보드 "$here/ecam.py --name $(hostname) --host 0.0.0.0 --port $port --peer $remote=http://$address:$port" \
  > ~/.config/systemd/user/ecam.service
systemctl --user daemon-reload
systemctl --user enable ecam
systemctl --user restart ecam
echo "http://localhost:$port"
echo "http://$(ip -4 route get 1.1.1.1 | sed -n 's/.* src \([0-9.]*\).*/\1/p'):$port (같은 공유기에 연결된 폰)"
