FROM ghcr.io/music-assistant/server:2.10.14@sha256:7a2c25e78ed47ee2752c6b6e0667e561f9c40195dd1f017d0adf20dedb7ad8e0

COPY aec_reference.py aec_reference.patch apply_aec_reference_patch.py /tmp/aec-reference/
RUN /app/venv/bin/python /tmp/aec-reference/apply_aec_reference_patch.py \
    && rm -rf /tmp/aec-reference

COPY apply_spotify_daylist_patch.py /tmp/apply_spotify_daylist_patch.py
RUN /app/venv/bin/python /tmp/apply_spotify_daylist_patch.py \
    && rm /tmp/apply_spotify_daylist_patch.py

COPY install_airplay_direct.py airplay_cache.py airplay_direct.py airplay_direct.patch /tmp/airplay-direct/
RUN /app/venv/bin/python /tmp/airplay-direct/install_airplay_direct.py \
    && rm -rf /tmp/airplay-direct

COPY music-assistant-entrypoint.sh /usr/local/bin/
ENTRYPOINT ["/bin/sh", "/usr/local/bin/music-assistant-entrypoint.sh"]
CMD ["--data-dir", "/data", "--cache-dir", "/data/.cache"]
