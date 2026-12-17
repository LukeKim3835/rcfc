"""Phone app backend (Milestone 4): HTTP + WebSocket API, live view, photos.

* ``runtime``  owns the guarded arm, the camera and the one running job; Stop.
* ``camera``   camera interface (latest frame, JPEG) and a synthetic test camera.
* ``store``    photos (JPEG files) and an event log in SQLite.
* ``auth``     the shared access token.
* ``server``   the FastAPI application (``rcfc serve``).

FastAPI and Uvicorn come from the ``app`` extra; nothing here imports them at package level.
"""
