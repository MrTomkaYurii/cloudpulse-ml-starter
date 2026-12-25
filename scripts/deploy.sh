#!/usr/bin/env bash
# Випуск на один сервер із Docker. Якщо новий образ не пройшов живу перевірку, повертаємо попередній.
# DATABASE_URL=… scripts/deploy.sh <образ> <коміт>
set -euo pipefail
IMAGE=$1 COMMIT=$2 NAME=bikepulse PORT=${PORT:-7860}

start() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" --network host --memory 512m --read-only --tmpfs /tmp --cap-drop ALL -e DATABASE_URL "$1" >/dev/null
}

OLD=$(docker inspect --format '{{.Image}}' "$NAME" 2>/dev/null || true)
echo "Зараз працює: ${OLD:-нічого}"
start "$IMAGE"
if python3 scripts/smoke_test.py "http://127.0.0.1:$PORT" "$COMMIT"; then
  echo "ВИПУЩЕНО ${COMMIT:0:7}"
  exit 0
fi

echo "--- останні рядки журналу нового контейнера"
docker logs --tail 5 "$NAME" 2>&1 || true
[ -n "$OLD" ] || { echo "Повертатися нема до чого"; exit 1; }
SECONDS=0
start "$OLD"
python3 scripts/smoke_test.py "http://127.0.0.1:$PORT"
echo "ВІДКОТИЛИ за $SECONDS с. Користувачі знову на попередній версії."
exit 1
