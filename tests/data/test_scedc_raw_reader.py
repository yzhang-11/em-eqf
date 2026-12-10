from types import SimpleNamespace

import pandas as pd
import pytest

from src.catalogs import scedc


@pytest.mark.parametrize("local", [False, True], ids=["download", "local"])
def test_scedc_keeps_first_event_after_commented_header(monkeypatch, tmp_path, local):
    text = ('#YYY/MM/DD HH:mm:SS.ss ET GT MAG M LAT LON DEPTH Q EVID NPH NGRM\n'
            '1981/01/01 01:49:29.23 eq l 2.27 h 33.724 -118.832 0.6 A 3301561 30 161\n'
            '1981/01/01 04:13:55.64 eq l 2.26 n 33.249 -115.967 1.0 A 3301565 46 161\n'
            '1981/01/01 05:12:00.00 qb l 3.00 n 33.249 -115.967 1.0 A 3301566 15 50\n'
            '1981/01/01 06:00:00.00 eq l 2.00 n 33.249 -115.967 1.0 A 3301567 15 50\n'
            '1981/01/01 07:00:00.00 eq l 1.99 n 33.249 -115.967 1.0 A 3301568 15 50\n')
    catalog = object.__new__(scedc.SCEDC)
    catalog.catalog_file = None
    catalog.root_dir = tmp_path
    catalog.raw_catalog = tmp_path / "scedc_1981_2019.catalog"
    if local:
        catalog.raw_catalog.write_text(text)
        monkeypatch.setattr(scedc.requests, "get", lambda **kwargs: pytest.fail("unexpected download"))
    else:
        monkeypatch.setattr(scedc.requests, "get", lambda **kwargs: SimpleNamespace(content=text.encode()))
    catalog.metadata = {'start_ts': pd.Timestamp('1981-01-01'),
                        'end_ts': pd.Timestamp('1982-01-01'), 'mag_completeness': 2.}
    catalog.generate_catalog()
    frame = pd.read_csv(tmp_path / 'catalog.csv')
    assert frame.ET.tolist() == ["eq", "eq", "eq"]
    assert frame.M.tolist() == ["h", "n", "n"]
    assert frame.EVID.tolist() == [3301561, 3301565, 3301567]
    assert frame.magnitude.tolist() == [2.27, 2.26, 2.0]
