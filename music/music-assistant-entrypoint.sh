#!/bin/sh
set -eu

# Hoast binds its AEC socket as UID/GID 1000; Music Assistant sends reference PCM.
mkdir -p /data/aec-reference
chown 1000:1000 /data/aec-reference
chmod 0770 /data/aec-reference

exec /usr/local/bin/entrypoint.sh "$@"
