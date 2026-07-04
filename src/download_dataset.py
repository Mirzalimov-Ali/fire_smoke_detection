from roboflow import Roboflow

from src.config import (
    ROBOFLOW_API_KEY,
    WORKSPACE,
    PROJECT,
    VERSION,
    DATASET_FORMAT,
)


def download_dataset():
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)

    project = rf.workspace(WORKSPACE).project(PROJECT)

    dataset = project.version(VERSION).download(DATASET_FORMAT)

    return dataset