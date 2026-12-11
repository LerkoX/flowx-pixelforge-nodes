import time

from flowx_client import emit

emit(
    task_id="mock_task_0000000000",
    status="succeeded",
    file_path="~/flowx-output/mm-video_mock.mp4",
    model="MiniMax-H3",
    elapsed_seconds=int(time.time() % 600),
)
