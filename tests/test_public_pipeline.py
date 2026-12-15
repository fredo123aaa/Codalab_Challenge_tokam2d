"""Exercise the real command-line pipeline with generated synthetic data."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET

import h5py
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def write_frames(path, indices, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as handle:
        handle['density'] = np.full((len(indices), 8, 8), value, np.float32)
        handle['indices'] = indices


def write_labels(path, indices):
    root = ET.Element('annotations')
    for index in indices:
        image = ET.SubElement(
            root, 'image', name=f'{index}.png', width='8', height='8'
        )
        ET.SubElement(image, 'box', xtl='1', ytl='1', xbr='5', ybr='5')
    ET.ElementTree(root).write(path)


def run_cli(script, *args, cwd, env):
    result = subprocess.run(
        [sys.executable, str(REPO / script), *map(str, args)],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('mode, expected', [
    ('perfect', 1.0), ('miss', 0.0), ('empty', 0.0)
])
def test_ingestion_and_scoring_cli(tmp_path, mode, expected):
    inputs = tmp_path / 'inputs'
    reference = tmp_path / 'reference'
    reference.mkdir()
    predictions = tmp_path / 'predictions'
    output = tmp_path / 'scores'
    write_frames(inputs / 'train/blob_i.h5', [1, 2], 1)
    write_labels(inputs / 'train/blob_i.xml', [1, 2])
    splits = {'test': [11, 12, 13], 'private_test': [31, 32, 33]}
    for value, (split, indices) in enumerate(splits.items(), start=2):
        write_frames(inputs / split / f'{split}.h5', indices, value)
        # Labels stay outside the ingestion input directory.
        write_labels(reference / f'{split}_labels.xml', indices)
    env = {**os.environ, 'TOKAM_SMOKE_MODE': mode}
    # The fixture model avoids downloads, training and access to real labels.
    run_cli(
        'ingestion_program/ingestion.py', '--data-dir', inputs,
        '--output-dir', predictions, '--submission-dir',
        REPO / 'tests/fixtures', cwd=tmp_path, env=env
    )
    assert {p.name for p in predictions.iterdir()} == {
        'metadata.json', 'test_predictions.xml', 'private_test_predictions.xml'
    }
    for split, indices in splits.items():
        images = ET.parse(predictions / f'{split}_predictions.xml').findall('image')
        assert [image.attrib['index'] for image in images] == [
            f'{split}-{index}' for index in indices
        ]
        for image in images:
            boxes = image.findall('box')
            assert len(boxes) == (0 if mode == 'empty' else 1)
            if boxes:
                assert float(boxes[0].attrib['score']) == pytest.approx(0.9)
    run_cli(
        'scoring_program/scoring.py', '--reference-dir', reference,
        '--prediction-dir', predictions, '--output-dir', output,
        cwd=tmp_path, env=env
    )
    scores = json.loads((output / 'scores.json').read_text())
    for split in splits:
        assert scores[split] == pytest.approx(expected)
    timings = json.loads((predictions / 'metadata.json').read_text())
    for key in ['train_time', 'test_time']:
        assert math.isfinite(timings[key]) and timings[key] >= 0
        assert scores[key] == timings[key]
