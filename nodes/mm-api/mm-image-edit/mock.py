import json

from flowx_client import emit

emit(file_path="~/flowx-output/mm-edit_mock_0.png",
     file_paths=json.dumps(["~/flowx-output/mm-edit_mock_0.png"]), count=1)
