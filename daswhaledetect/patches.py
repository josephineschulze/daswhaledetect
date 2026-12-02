"""
Monkey-patch for das4whales 0.2.2's get_metadata_asn, which doesn't
handle the 2020-era ASN file layout (no header/dx, missing cableSpec, etc).
Remove this once das4whales itself supports both layouts.
"""
import os
import logging
import h5py
import numpy as np
import das4whales as dw

logger = logging.getLogger("daswhaledetect.patches")


def _patched_get_metadata_asn(filepath: str):
    basename = os.path.basename(filepath).lower()
    fullpath = filepath.lower()

    with h5py.File(filepath, 'r') as fp:
        has_header_dx = 'header' in fp and 'dx' in fp['header']

        if not has_header_dx or '2020' in fullpath or '2020' in basename:
            # ----- 2020-era layout -----
            dt_s = fp['header']['dt'][()]
            fs = 1.0 / float(np.squeeze(dt_s))
            roi_dec = fp['demodSpec']['roiDec'][()]
            dx = 1.021 * float(np.squeeze(roi_dec))
            nx = int(np.squeeze(fp['acqSpec']['nChannels'][()]))
            ns = int(np.squeeze(fp['acqSpec']['nSamples'][()]))

            if 'GL' in fp['header']:
                GL = float(np.squeeze(fp['header']['GL'][()]))
            else:
                GL = 2.0 * dx
                logger.warning("get_metadata_asn: no header/GL in %s, defaulting GL=2*dx=%.4f", filepath, GL)

            if 'cableSpec' in fp and 'refIndex' in fp['cableSpec']:
                n = float(np.squeeze(fp['cableSpec']['refIndex'][()]))
            else:
                n = 1.47
                logger.warning("get_metadata_asn: no cableSpec/refIndex in %s, defaulting n=%.2f", filepath, n)

            scale_factor = (2 * np.pi) / (2 ** 16) * (1550.12e-9) / (0.78 * 4 * np.pi * n * GL)
            start_dist = 0.0
            end_dist = start_dist + nx * dx
        else:
            # ----- 2022+ layout (original, unchanged) -----
            fs = 1 / fp['header']['dt'][()]
            dx = fp['header']['dx'][()] * fp['demodSpec']['roiDec'][()]
            dx = dx[0]
            nx = fp['header']['dimensionRanges']['dimension1']['size'][()]
            nx = nx[0]
            ns = fp['header']['dimensionRanges']['dimension0']['size'][()]
            GL = fp['header']['gaugeLength'][()]
            n = fp['cableSpec'].get('refractiveIndex', fp['cableSpec'].get('refractiveIndexes'))[()]
            scale_factor = fp['header']['sensitivities'][()]
            start_dist = fp['demodSpec']['roiStart'][()] * fp['header']['dx'][()]
            end_dist = fp['demodSpec']['roiEnd'][()] * fp['header']['dx'][()] + dx

        return {'fs': fs, 'dx': dx, 'ns': ns, 'GL': GL, 'nx': nx,
                'scale_factor': scale_factor, 'start_dist': start_dist, 'end_dist': end_dist}


from datetime import datetime, timezone

_orig_load_das_data = dw.data_handle.load_das_data


def _patched_load_das_data(filename, selected_channels, metadata, interrogator='optasense'):
    """Fast ASN loader: read the whole contiguous (time x channel) array in one
    sequential read, then slice channels in RAM. Strided column slicing straight
    from the file makes HDF5 do thousands of tiny 4 KB reads (very slow)."""
    if interrogator != 'asn':
        return _orig_load_das_data(filename, selected_channels, metadata, interrogator=interrogator)

    c0, c1, step = selected_channels
    with h5py.File(filename, 'r') as fp:
        raw = fp['data'][()]                       # (nt, nx) int32, ~774 MB, one read
        t0 = float(np.squeeze(fp['header']['time'][()]))

    tr = raw[:, c0:c1:step].T.astype(np.float64) * metadata['scale_factor']
    del raw
    tx = np.arange(tr.shape[1]) / metadata['fs']
    dist = (np.arange(tr.shape[0]) * step + c0) * metadata['dx']
    file_begin = datetime.fromtimestamp(t0, tz=timezone.utc)
    return tr, tx, dist, file_begin


def apply():
    dw.data_handle.get_metadata_asn = _patched_get_metadata_asn
    dw.data_handle.load_das_data = _patched_load_das_data