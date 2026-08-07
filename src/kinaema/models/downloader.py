# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

import os
import logging
import urllib.request


MODEL_URL_DICT = {
    "dino2": {
        "vit_small": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
        "vit_base": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
    },
}


logger = logging.getLogger(__name__)


def get_model_checkpoint_path(model, arch) -> str:
    local_model_dir = os.environ.get("LOCAL_MODEL_DIR", "data/pretrained_models")
    local_path = os.path.join(local_model_dir, "{}_{}".format(model, arch), "model.pth")

    if os.path.isfile(local_path):
        return local_path

    os.makedirs(os.path.dirname(local_path), mode=0o777, exist_ok=True)
    url = MODEL_URL_DICT[model][arch]
    logger.info(
        "Downloading '{} - {}' checkpoint from '{}' to '{}'".format(
            model, arch, url, local_path
        )
    )
    # download to a temporary file first so that an interrupted download
    # does not leave a corrupt file behind that passes the cache check above
    urllib.request.urlretrieve(url, local_path + ".tmp")
    os.replace(local_path + ".tmp", local_path)
    return local_path
